"""V2.1/V2 full-shard training runner. Plan mode runs on CPU without opening RGB records."""
import argparse
from collections import Counter
from datetime import timedelta
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import torch
from torch import distributed as dist
from torch.distributed import checkpoint as dcp
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict
from torch.distributed.fsdp import BackwardPrefetch, FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from train_wan_v2_spatial import lr_scale
from v21_final_sample import Schedule, batch_slots
from v21_inherit_intent_index import InheritedWindows
from wan_v21_final_batch import build_intent, encode_batch, make_action_fm, make_video_fm
from wan_v21_full_init import NativeBlock, build
from wan_v21_model import generate_prefix, prepare_heatmap
from wan_v2_event_contract import action_loss, video_loss


def verify_index(cfg):
    sealed = json.loads(Path(cfg["manifest"]).read_text())
    index = Path(sealed["data"])
    if sealed["split"] != "Train" or sealed["sha256"] != cfg["sqlite_sha256"]:
        raise ValueError("wrong frozen Train dataset version")
    with index.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != cfg["sqlite_sha256"]:
            raise ValueError("frozen SQLite checksum mismatch")
    if cfg["world_size"] * cfg["per_rank_microbatch"] * cfg["accumulation"] != cfg["global_batch"]:
        raise ValueError("effective batch mismatch")
    return index


def paired_path(schedule, row):
    if row["route"] == "PATH":
        return row
    category = (row["source"], row["length"], "PATH")
    groups = schedule.condition_options(category, row["row"], row["t"])
    options = [option for group in groups for option in group]
    if not options:
        raise ValueError(f"no legal PATH match for {row}")
    # Prefer the original operation, then the same mode and historical compatible path.
    oid, mode, pool, granularity, steps = min(options, key=lambda c: (
        c[0] != row["operation"], c[1] != row["mode"], c[2] != "historical", c[0]))
    return dict(row, route="PATH", operation=oid, mode=mode, pool=pool,
                granularity=granularity, operation_steps=steps, variant="raw")


def plan(cfg, schedule, step):
    replicas = cfg["global_batch"] // 64
    slots = [slot for part in range(replicas) for slot in batch_slots(
        cfg["world_size"], True, replay_quota=2, step=step * replicas + part, replay_routes=True)]
    rows = schedule.draw_slots(random.Random(cfg["seed"] + step), slots)
    observed = (Counter(r["source"] for r in rows), Counter(r["route"] for r in rows),
                Counter(r["length"] for r in rows), Counter(r["rank"] for r in rows))
    quota = cfg["quota"]
    target = (dict(zip(("expert","cf","reverse"), quota["source"], strict=True)),
              dict(zip(("PATH","SUBTASK"), quota["scheduled_intent"], strict=True)),
              dict(zip((16,12,8,4), quota["length"], strict=True)),
              dict.fromkeys(range(cfg["world_size"]), cfg["global_batch"] // cfg["world_size"]))
    if observed != target:
        raise ValueError(f"actual mixed batch differs from configured quotas: {observed}")
    return rows


def smoke_plan(cfg, index, count):
    schedule = Schedule(index)
    replacements = Counter()
    for step in range(count):
        for row in plan(cfg, schedule, step):
            matched = paired_path(schedule, row)
            assert all(matched[k] == row[k] for k in ("row","t","length","rank","source"))
            if row["route"] == "SUBTASK":
                replacements["text_slots"] += 1
                replacements["changed_operation"] += matched["operation"] != row["operation"]
                replacements["changed_mode"] += matched["mode"] != row["mode"]
    return dict(updates_planned=count, substitutions=dict(replacements), quota=cfg["quota"])


def wrap(module, device):
    return FSDP(module, auto_wrap_policy=ModuleWrapPolicy({NativeBlock}), device_id=device,
                use_orig_params=True, sharding_strategy=ShardingStrategy.FULL_SHARD,
                mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                               cast_root_forward_inputs=False),
                limit_all_gathers=True, backward_prefetch=BackwardPrefetch.BACKWARD_POST)


def optimizer_and_scheduler(groups, cfg, side):
    settings = cfg["optimizer"]
    optimizer = torch.optim.AdamW([dict(params=p, name=name,
                                        lr=settings["lr"]["video_spatial" if name == "video_heatmap" else name])
                                   for name,p in groups.items()],
                                  weight_decay=settings["weight_decay"], fused=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: lr_scale(
        i+1, settings[f"{side}_warmup"], cfg["updates"]))
    return optimizer, scheduler


def checkpoint_state(video, action, ov, oa, sv, sa):
    options = StateDictOptions(full_state_dict=False, cpu_offload=True, ignore_frozen_params=True)
    mv, xv = get_state_dict(video, ov, options=options)
    ma, xa = get_state_dict(action, oa, options=options)
    return dict(video=mv, action=ma, video_optimizer=xv, action_optimizer=xa,
                video_scheduler=sv.state_dict(), action_scheduler=sa.state_dict()), options


def save(root, step, cfg, models, optimizers, schedulers, rank):
    start = time.monotonic()
    work = root/f"step_{step:05d}.partial"
    final = root/f"step_{step:05d}"
    if rank == 0:
        if final.exists():
            raise FileExistsError(final)
        work.mkdir()
    dist.barrier()
    state, _ = checkpoint_state(*models, *optimizers, *schedulers)
    dcp.save(state, checkpoint_id=work/"distributed")
    dist.barrier()
    if rank == 0:
        (work/"progress.json").write_text(json.dumps(dict(step=step, config=cfg), indent=2)+"\n")
        work.rename(final)
        size = sum(p.stat().st_size for p in final.rglob("*") if p.is_file())
        with (root/"checkpoints.jsonl").open("a") as log:
            print(json.dumps(dict(step=step,seconds=time.monotonic()-start,bytes=size)),file=log)
    dist.barrier()


def restore(path, cfg, models, optimizers, schedulers):
    metadata = json.loads((path/"progress.json").read_text())
    if metadata["config"] != cfg:
        raise ValueError("checkpoint configuration mismatch")
    state, options = checkpoint_state(*models, *optimizers, *schedulers)
    dcp.load(state, checkpoint_id=path/"distributed")
    for side, model, optimizer, scheduler in zip(("video","action"),models,optimizers,schedulers,strict=True):
        # Frozen config-derived container keys were omitted intentionally.
        set_state_dict(model, optimizer, model_state_dict=state[side],
                       optim_state_dict=state[f"{side}_optimizer"],
                       options=StateDictOptions(strict=False, full_state_dict=options.full_state_dict,
                                                cpu_offload=options.cpu_offload))
        scheduler.load_state_dict(state[f"{side}_scheduler"])
    return metadata["step"]


@torch.no_grad()
def gradient_snapshot(module):
    return {name: (grad.detach().to(device="cpu", copy=True) if (grad := p.grad) is not None else None)
            for name, p in module.named_parameters()}


@torch.no_grad()
def check_gradients(module, snapshot, phase):
    changed = []
    for name, p in module.named_parameters():
        before, after = snapshot[name], p.grad
        if before is None and after is None:
            continue
        if (before is None or after is None or before.shape != after.shape
                or before.dtype != after.dtype or not torch.equal(before, after.detach().cpu())):
            changed.append(name)
    if changed:
        raise ValueError(f"{phase} changed {len(changed)} gradient shards: {changed[:8]}")


@torch.no_grad()
def sampled_values(parameters):
    return [p.reshape(-1)[:32].detach().float().cpu().clone() for p in parameters if p.numel()]


def memory():
    return dict(allocated_gib=torch.cuda.memory_allocated()/2**30,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)


def trim_text_cache(cache, limit=32):
    while len(cache) > limit:
        del cache[next(iter(cache))]


def run(cfg, index, root, limit, smoke, resume, startup_audit_updates, recovery_every=0):
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=45))
    if dist.get_world_size() != cfg["world_size"]:
        raise ValueError("wrong distributed world size")
    if rank == 0:
        root.mkdir(parents=True)
        if recovery_every:
            (root/"recovery").mkdir()
        (root/"resolved_config.json").write_text(json.dumps(cfg, indent=2)+"\n")
    dist.barrier()
    native, pipe, video, action, vg, ag = build(cfg, device)
    asset = pipe.visual_tower.frontend.reference_assets
    heatmap_settings = cfg.get("video_heatmap_spatial")
    if rank == 0 and heatmap_settings is not None:
        (root/"parameter_groups.json").write_text(json.dumps(
            {k:sum(p.numel() for p in v) for k,v in (vg|ag).items()},indent=2)+"\n")
    dv, da = wrap(video, device), wrap(action, device)
    models = (dv,da)
    ov, sv = optimizer_and_scheduler(vg,cfg,"video")
    oa, sa = optimizer_and_scheduler(ag,cfg,"action")
    optimizers, schedulers = (ov,oa),(sv,sa)
    initial = restore(resume,cfg,models,optimizers,schedulers) if resume else 0
    frozen = [*asset.vae.parameters(),*asset.text_encoder.parameters(),
              *(p for m in models for p in m.parameters() if not p.requires_grad)]
    initial_frozen = sampled_values(frozen) if smoke or initial < startup_audit_updates else []
    schedule, loader = Schedule(index), InheritedWindows(index.parent)
    try:
        with (root/f"rank_{rank:02d}.jsonl").open("x",buffering=1) as log:
            for i in range(initial, limit):
                audit = smoke or i < startup_audit_updates
                start = time.monotonic()
                diagnostics = 0.
                torch.cuda.reset_peak_memory_stats()
                rows = plan(cfg,schedule,i)
                total_valid = sum(row["length"] for row in rows)
                local = [r for r in rows if r["rank"] == rank]
                if cfg["variant"] == "v2":
                    local = [paired_path(schedule,row) for row in local]
                for optimizer in optimizers:
                    optimizer.zero_grad(set_to_none=True)
                mb = cfg["per_rank_microbatch"]
                measures = []
                heatmap_timing = []
                for j in range(cfg["accumulation"]):
                    choices = local[j*mb:(j+1)*mb]
                    torch.manual_seed(cfg["seed"] + 1000*i + 10*rank + j)
                    samples = [loader.load(r["operation"],r["t"],r["length"],r["route"],r["variant"])
                               for r in choices]
                    local_valid = sum(r["length"] for r in choices)
                    scale = cfg["world_size"] * local_valid / total_valid
                    before_action = gradient_snapshot(da) if audit else None
                    with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
                        intent = build_intent(samples,asset,device)
                        video_inputs = {}
                        if heatmap_settings is not None:
                            if audit:
                                raster_start = torch.cuda.Event(enable_timing=True)
                                raster_end = torch.cuda.Event(enable_timing=True)
                                raster_start.record()
                            video_inputs["heatmap"] = prepare_heatmap(intent, heatmap_settings["sigma_px"])
                            if audit:
                                raster_end.record()
                                heatmap_timing.append((raster_start, raster_end))
                        # Native cache keys include all prompts in the entire minibatch.
                        # Bound retained embeddings during long mixed-SUBTASK training.
                        trim_text_cache(asset.text_embedding_cache)
                        anchor,sup,encoded = encode_batch(samples,native,pipe,device)
                        t,noisy,target,weight = make_video_fm(sup,native)
                        flow,_ = dv(anchor,noisy,t,intent,**video_inputs)
                        lv,region = video_loss(flow,target,weight,sup)
                    (lv*scale).backward()
                    after_video = memory()
                    lv_value = float(lv.detach())
                    del flow,lv,noisy,target
                    if audit:
                        begin = time.monotonic()
                        check_gradients(da, before_action, "Video FM on Action")
                        del before_action
                        # FSDP resharding creates new Tensor views of the same gradient storage.
                        before_video = gradient_snapshot(dv)
                        previous_views = [id(p.grad) for p in dv.parameters()]
                        diagnostics += time.monotonic()-begin
                    with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
                        with torch.no_grad():
                            cache = generate_prefix(dv,anchor,torch.randn_like(sup.video),intent,**video_inputs)
                        if len(cache) != 30 or any(x.requires_grad or x.grad_fn is not None for p in cache for x in p):
                            raise ValueError("invalid detached 30-layer prefix cache")
                        after_prefix = memory()
                        replaced_views = None
                        if audit:
                            torch.cuda.synchronize()
                            begin = time.monotonic()
                            replaced_views = sum(id(p.grad) != previous for p, previous in
                                                 zip(dv.parameters(), previous_views, strict=True))
                            check_gradients(dv, before_video, "no-grad Video prefix on Video")
                            diagnostics += time.monotonic()-begin
                        art,noisy,target = make_action_fm(sup,native)
                        flow = da(noisy,art.slot_timesteps,intent.state,cache,intent)
                        la = action_loss(flow,target,art.slot_timesteps,art.scheduler,sup)
                    (la*scale).backward()
                    if audit:
                        torch.cuda.synchronize()
                        begin = time.monotonic()
                        check_gradients(dv, before_video, "Action FM on Video")
                        del before_video
                        if any(p.grad is not None for p in frozen):
                            raise ValueError("Frozen parameter received a gradient")
                        diagnostics += time.monotonic()-begin
                    measures.append(dict(video=lv_value,action=float(la.detach()),valid_actions=local_valid,
                        valid_video=int(region["valid_count"]),encoded=encoded,video_memory=after_video,
                        prefix_memory=after_prefix,action_memory=memory(),fsdp_grad_views_replaced=replaced_views,
                        region={k:[float(x) for x in val] if isinstance(val,tuple) else float(val)
                                for k,val in region.items()}))
                    del flow,la,cache,sup,art,noisy,target,intent,anchor,samples
                grad = [float(model.clip_grad_norm_(cfg["optimizer"]["grad_clip"])) for model in models]
                finite = all(math.isfinite(v) for v in grad + [m[k] for m in measures for k in ("action","video")])
                failures = torch.tensor(not finite,device=device,dtype=torch.int32)
                dist.all_reduce(failures,op=dist.ReduceOp.MAX)
                if int(failures):
                    raise FloatingPointError(f"nonfinite losses or gradient norms at step {i+1}: {measures}, {grad}")
                if audit:
                    torch.cuda.synchronize()
                    begin = time.monotonic()
                    before_step = {k:sampled_values(p) for k,p in (vg|ag).items()}
                    diagnostics += time.monotonic()-begin
                lrs = {g["name"]:g["lr"] for opt in optimizers for g in opt.param_groups}
                for optimizer,scheduler in zip(optimizers,schedulers,strict=True):
                    optimizer.step()
                    scheduler.step()
                changed = {}
                frozen_matches = None
                if audit:
                    torch.cuda.synchronize()
                    begin = time.monotonic()
                    finite_update = True
                    for key,parameters in (vg|ag).items():
                        now = sampled_values(parameters)
                        finite_update &= all(bool(torch.isfinite(p).all()) for p in now)
                        count = sum(int(torch.count_nonzero(a != b))
                                    for a,b in zip(before_step[key],now,strict=True))
                        changes = torch.tensor(count,device=device)
                        dist.all_reduce(changes)
                        changed[key] = int(changes)
                    if not all(changed.values()):
                        raise ValueError(f"optimizer groups had no sampled changes: {changed}")
                    frozen_matches = all(torch.equal(a,b) for a,b in
                                         zip(initial_frozen,sampled_values(frozen),strict=True))
                    failures = torch.tensor(not (finite_update and frozen_matches),device=device,dtype=torch.int32)
                    dist.all_reduce(failures,op=dist.ReduceOp.MAX)
                    if int(failures):
                        raise FloatingPointError(f"nonfinite sampled parameter or frozen-state change at step {i+1}")
                    diagnostics += time.monotonic()-begin
                torch.cuda.synchronize()
                seconds = time.monotonic()-start
                training_seconds = seconds-diagnostics
                print(json.dumps(dict(step=i+1,microbatches=measures,grad=grad,lr=lrs,memory=memory(),
                    seconds=seconds,training_seconds=training_seconds,diagnostic_seconds=diagnostics,
                    local_samples_per_sec=len(local)/training_seconds,windows=local,
                    text_cache_entries=len(asset.text_embedding_cache),
                    heatmap_prepare_ms=sum(a.elapsed_time(b) for a,b in heatmap_timing) if heatmap_timing else None,
                    state_entries=[len(opt.state) for opt in optimizers],changed_samples=changed,
                    startup_audit=audit,frozen_samples_match=frozen_matches,
                    gradient_isolation_passed=True if audit else None,
                    global_exposure=(i+1)*cfg["global_batch"])),file=log)
                if i+1 in cfg["checkpoint_steps"] or (smoke and i+1 == limit):
                    save(root,i+1,cfg,models,optimizers,schedulers,rank)
                elif recovery_every and (i+1) % recovery_every == 0:
                    recovery = root/"recovery"
                    save(recovery,i+1,cfg,models,optimizers,schedulers,rank)
                    if rank == 0:
                        newest = recovery/f"step_{i+1:05d}"
                        for previous in recovery.glob("step_[0-9][0-9][0-9][0-9][0-9]"):
                            if previous != newest and (previous/"progress.json").is_file():
                                shutil.rmtree(previous)
                    dist.barrier()
    finally:
        loader.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("config",type=Path)
    parser.add_argument("--plan-only",type=int,metavar="BATCHES")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--updates",type=int)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--startup-audit-updates",type=int,default=0)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--recovery-every",type=int,default=0)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())
    index=verify_index(cfg)
    if args.plan_only is not None:
        print(json.dumps(smoke_plan(cfg,index,args.plan_only),indent=2))
    else:
        if args.output is None:
            parser.error("--output is required")
        limit = cfg["updates"] if args.updates is None else args.updates
        if not 0 < limit <= cfg["updates"]:
            parser.error("updates outside resolved budget")
        if args.recovery_every < 0:
            parser.error("--recovery-every must be nonnegative")
        run(cfg,index,args.output,limit,args.smoke,args.resume,args.startup_audit_updates,args.recovery_every)
