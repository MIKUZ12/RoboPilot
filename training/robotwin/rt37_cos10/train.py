"""Two-node RoboTwin training, with in-run validation of the first updates."""
import argparse
import time
import json
import os
from datetime import timedelta
from pathlib import Path
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
import yaml


def as_list(rows):
    return rows


from robopilot.train import make_optimizer
from .rates import GroupRates, NAMES

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("train.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", help="DeepSpeed tag under output/checkpoints")
    parser.add_argument("--resume-from", type=Path, help="Source DeepSpeed checkpoint directory")
    parser.add_argument("--tos", action="store_true")
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    import deepspeed
    from robopilot.foundation import load_native
    from .online import AugmentedTraining
    from robopilot.startup import Startup, save_checkpoint, restore
    from robopilot.retention import after_save
    dist.init_process_group("nccl", timeout=timedelta(minutes=40))
    rank, world = dist.get_rank(), dist.get_world_size()
    cfg = yaml.safe_load(args.config.read_text())
    tr = cfg['training']
    out = args.output
    ckpt = out/'checkpoints'
    if args.tos:
        from rp37_archive.store import uri, save_tos, publish, metrics as ship_metrics
        ckpt = out/'tos_transfer'/'checkpoints'
        save_checkpoint = save_tos
    if world != 16 or tr['accumulate'] != 1:
        raise ValueError("This launch expects 16 GPUs and a single microbatch/update")
    if not rank:
        out.mkdir(parents=True, exist_ok=bool(args.resume))
    dist.barrier()

    origin_time=time.monotonic()
    def log(**fields):
        if not rank:
            line = json.dumps(dict(time_utc=time.time(), elapsed_s=time.monotonic()-origin_time, **fields), allow_nan=False)
            print(line, flush=True)
            with (out/'metrics.jsonl').open('a') as f:
                f.write(line+'\n')

    dataset_version = cfg.get("dataset", "v3.5")
    from .data import RGBRows, DrawSampler
    if dataset_version != "robotwin-v3.7" or cfg["preencoded"]:
        raise ValueError("Requires fresh per-draw VAE")
    ds = RGBRows(cfg)
    assert len(ds)==549787 and tr["batch"]==8 and tr["epochs"]==10
    sampler = DrawSampler(ds, cfg['sampling'], rank, world, tr['batch'], tr['seed'])
    loader = DataLoader(ds, sampler=sampler, batch_size=tr['batch'], drop_last=True,
                        num_workers=tr['workers'], collate_fn=as_list, persistent_workers=tr['workers']>0,
                        multiprocessing_context='spawn' if tr['workers'] else None)
    torch.manual_seed(tr['seed'])
    log(event="loading", ranks=world, device=torch.cuda.get_device_name(),
        steps_per_epoch=sampler.steps, sampling=sampler.stats,color_jitter=cfg["color_jitter"],rgb_source="tmpfs" if ds.folder else "hdf5")
    native = load_native(str(Path(cfg['foundation'])/'checkpoint_step_154000.safetensors'),
                         device=f"cuda:{local_rank}", checkpointing=cfg["checkpointing"])
    model = AugmentedTraining(native, **cfg["model"])
    if not cfg.get("prefix_text",False):model.prefix_mode=False
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert model.mode=="joint" and trainable==6046344832, (model.mode,trainable)
    assert len(model.injector.projections)==native.video_backbone.num_layers
    log(event="architecture", name="RoboPilot V3.7", trainable=trainable,
        injection_layers=len(model.injector.projections), sep_projection=cfg["model"]["split_sep_projections"])

    engine_cfg = {
        "train_micro_batch_size_per_gpu": tr["batch"],
        "gradient_accumulation_steps": tr['accumulate'],
        "bf16": {"enabled": True},
        "zero_optimization": {"stage": 2, "overlap_comm": True, "reduce_bucket_size": 100000000,
                              "allgather_bucket_size": 100000000},
        "gradient_clipping": 1.0, "zero_allow_untested_optimizer": True,
        "steps_per_print": 100,
    }
    optimizer = make_optimizer(model, tr)
    rates = GroupRates(tr, sampler.steps)
    assert rates.total==42950 and rates.warmup==2147
    from robopilot.model import sep_parameters
    groups=[set(g['params']) for g in optimizer.param_groups]
    assert tuple(float(g['lr']) for g in optimizer.param_groups)==rates.peaks
    assert groups[1]==set(model.injector.parameters())
    assert groups[2]==set(sep_parameters(native.video_backbone.dit))
    assert groups[0]==set(p for p in model.parameters() if p.requires_grad)-groups[1]-groups[2]
    assert set(model.encoder.parameters()) <= groups[0]
    group_sizes=[sum(p.numel() for p in a) for a in groups]
    assert min(group_sizes)>0 and sum(group_sizes)==trainable
    log(event="optimizer_groups",group_sizes=dict(zip(NAMES,group_sizes)),schedule=rates.meta(),
        betas=list(optimizer.param_groups[0]['betas']),weight_decay=optimizer.param_groups[0]['weight_decay'])
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=engine_cfg)
    if engine.optimizer.optimizer is not optimizer:
        raise RuntimeError("Expected ZeRO-2 to wrap the supplied AdamW")
    del groups
    if not rank and (not args.resume or not (out/"run.json").exists()):
        meta = dict(config=cfg, engine=engine_cfg, ranks=world, steps_per_epoch=sampler.steps, schedule=rates.meta(), group_sizes=dict(zip(NAMES,group_sizes)))
        if args.tos:
            meta.update(checkpoints=uri(out)+"/checkpoints", resumed_from=str(args.resume_from), resume_tag=args.resume)
            ckpt.mkdir(parents=True, exist_ok=True)

        (out/"run.json").write_text(json.dumps(meta, indent=2))
        if args.tos:
            publish(out/"run.json", ckpt.parent/"run.json")
    if args.resume:
        restore(engine, args.resume_from or ckpt, args.resume)
        log(event="resume", source=str(args.resume_from or ckpt), step=engine.global_steps, destination=uri(out) if args.tos else str(ckpt))
    engine.train()
    start = engine.global_steps
    probe = Startup(model) if start < 3 else None
    total = tr.get('max_steps', tr['epochs']*sampler.steps)
    origin = 0
    if not origin <= start < total:
        raise ValueError((origin, start, total))
    assert total==rates.total and sampler.steps==4295
    rates.apply(optimizer, start+1)
    log(event="ready", start=start, total=total, global_batch=world*tr["batch"], dataset=dataset_version, preencoded=cfg.get("preencoded", False),
        learning_rates=[g["lr"] for g in optimizer.param_groups])
    last_step = start
    wall = time.monotonic()
    for epoch in range((start-origin)//sampler.steps, (total-origin+sampler.steps-1)//sampler.steps):
        if hasattr(ds, "set_epoch"):
            ds.set_epoch(epoch)
        sampler.epoch = epoch
        sampler.offset = (engine.global_steps-origin) % sampler.steps
        for samples in loader:
            step = engine.global_steps + 1
            # Reproducible diffusion draws across an interruption, unique per GPU.
            torch.manual_seed(tr["seed"] + step*world + rank)
            samples=model.online(samples,verify=(step==1))
            result = engine(samples)
            if step==1:log(event="online_rgb",**model.proof)
            values = torch.stack([x.detach().float() for x in result.values()])
            dist.all_reduce(values)
            if not values.isfinite().all():
                raise FloatingPointError(f"nonfinite objective at {step}")
            engine.backward(result["loss"])
            rates.apply(optimizer, step)
            engine.step()
            group_rates = rates.verify(engine.optimizer.optimizer, step)
            norm = float(engine.get_global_grad_norm())
            if engine.global_steps != step or engine.skipped_steps or not 0 <= norm < float('inf'):
                raise FloatingPointError(f"invalid update at {step}, norm={norm}")
            if step <= 3 or step % 20 == 0 or step%4295==0 or step==total or step in (rates.warmup-1,rates.warmup,rates.warmup+1):
                now=time.monotonic()
                sec=(now-wall)/(step-last_step)
                wall,last_step=now,step
                metrics = dict(zip(result, (values/world).tolist()))
                log(step=step, epoch=epoch, learning_rates=group_rates, lr_scale=rates.factor(step), grad_norm=norm, peak_gib=torch.cuda.max_memory_allocated()/2**30,
                    seconds_per_step=sec, global_rows_s=world*tr["batch"]/sec,
                    prefix_text=model.prefix_mode, **metrics,
                    **(probe.verify(step) if probe else {}))
            if step == 2 and not args.tos:
                tag = save_checkpoint(engine, ckpt)
                restore(engine, ckpt, tag)
                if any(not torch.equal(v, probe.before[k]) for k,v in probe.values().items()):
                    raise RuntimeError("Projection restore mismatch")
                # Reload may copy frozen model tensors in-place. Reset version counters.
                probe.versions = [p._version for p in probe.frozen]
                log(event="restored", step=step, checkpoint=tag)
            if step == 3:
                probe.close()
                probe = None
                log(event='startup_passed', step=step, total=total)
                if not rank:
                    (out/"startup_passed").write_text("3\n")
            if step % tr["save_every"] == 0 or step == total or step==1000:
                tag = save_checkpoint(engine, ckpt)
                log(event="checkpoint", step=step, checkpoint=tag)
                if rank == 0 and not args.tos:
                    after_save(out)
                dist.barrier()
            if step == 40 and rank==0:
                (out/"startup_measured").write_text("40\n")
            if not rank and args.tos and (step in (40,110040) or step % 1000 == 0 or step % tr["save_every"] == 0):
                ship_metrics(out,step)
            if step == total:
                break
    if rank == 0:
        from safetensors.torch import save_file
        weights = {k: p.detach().cpu().contiguous() for k,p in model.named_parameters() if p.requires_grad}
        if args.tos:
            import tempfile
            with tempfile.TemporaryDirectory(dir="/dev/shm") as temp:
                export = Path(temp)/"robopilot.safetensors"
                save_file(weights, str(export))
                publish(export, ckpt.parent/export.name)
        else:
            save_file(weights, str(out/"robopilot.safetensors"))
    dist.barrier()
    log(event="finished", step=engine.global_steps, epochs=tr["epochs"], updates=total, trainable=trainable)
    if not rank:
        (out/"complete").write_text(str(engine.global_steps)+"\n")
        if args.tos:ship_metrics(out,engine.global_steps,final=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
