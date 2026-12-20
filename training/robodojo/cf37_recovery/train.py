"""Three-node RoboDojo training, with in-run validation of the first updates."""
import argparse,time,errno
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


class SourceRows(torch.utils.data.Dataset):
    """Expose source membership to logging only, outside the model sample."""
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return index >= self.dataset.base_len, self.dataset[index]


def make_optimizer(model, training):
    base_lr = float(training["lr"])
    injector_lr = float(training.get("injector_lr", base_lr))
    sep_lr = float(training.get("sep_lr", base_lr))
    params = [p for p in model.parameters() if p.requires_grad]
    injector, sep = set(), set()
    if injector_lr != base_lr and hasattr(model, "injector"):
        injector = set(model.injector.parameters())
    if sep_lr != base_lr and model.mode == "joint":
        from robopilot.model import sep_parameters
        sep = set(sep_parameters(model.native.video_backbone.dit))
        if not sep:
            raise ValueError("A distinct sep_lr requires model.split_sep_projections=true")
    if not injector and not sep:
        return torch.optim.AdamW(params, lr=base_lr)
    groups = [{"params": [p for p in params if p not in injector and p not in sep], "lr": base_lr}]
    for subset, lr in ((injector, injector_lr), (sep, sep_lr)):
        if subset:
            groups.append({"params": [p for p in params if p in subset], "lr": lr})
    return torch.optim.AdamW(groups, lr=base_lr)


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
    from robopilot.model import RoboPilot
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
    if world != 24 or tr['accumulate'] != 1:
        raise ValueError("This launch expects 24 GPUs and a single microbatch/update")
    if not rank:
        out.mkdir(parents=True, exist_ok=bool(args.resume))
    dist.barrier()

    # Keep metric writes off the critical path during a transient project quota outage.
    clock=time.monotonic()
    def flush():
        if rank:return
        spool=Path(os.environ['LOCAL_RESTORE'])/'metrics.pending'
        if spool.exists() and spool.stat().st_size:
            payload=spool.read_bytes()
            try:
                with (out/'metrics.jsonl').open('ab') as db:
                    db.write(payload)
                    db.flush()
                    os.fsync(db.fileno())
            except OSError as ex:
                if ex.errno not in (errno.EDQUOT,errno.ENOSPC):raise
                print('METRICS_SPOOLED',len(payload),flush=True)
                return
            spool.write_bytes(b'')
    def log(**fields):
        if not rank:
            fields.update(time_utc=time.time(),elapsed_s=time.monotonic()-clock)
            line = json.dumps(fields, allow_nan=False)
            print(line, flush=True)
            with (Path(os.environ['LOCAL_RESTORE'])/'metrics.pending').open('a') as f:
                f.write(line+'\n')
            flush()

    dataset_version = cfg.get("dataset", "v3.5")
    mixed = dataset_version == "v3.7-cf"
    if mixed:
        from robopilot_cf37.data import TrainingRows, WindowSampler
    elif dataset_version == "v3.7":
        from dataset37 import TrainingRows, WindowSampler
    elif dataset_version == "v3.5":
        from robopilot.sampling import TrainingRows, WindowSampler
    else:
        raise ValueError(f"Unknown dataset {dataset_version}")
    ds = TrainingRows(preencoded=cfg.get('preencoded', False)) if mixed or dataset_version == 'v3.7' else TrainingRows()
    sampler = WindowSampler(ds, cfg['sampling'], rank, world, tr['batch'], tr['seed'])
    loader = DataLoader(SourceRows(ds) if mixed else ds, sampler=sampler, batch_size=tr['batch'], drop_last=True,
                        num_workers=tr['workers'], collate_fn=as_list, persistent_workers=tr['workers']>0,
                        multiprocessing_context='spawn' if tr['workers'] else None)
    torch.manual_seed(tr['seed'])
    log(event="loading", ranks=world, device=torch.cuda.get_device_name(),
        steps_per_epoch=sampler.steps, sampling=sampler.stats)
    native = load_native(str(Path(cfg['foundation'])/'checkpoint_step_154000.safetensors'),
                         device=f"cuda:{local_rank}", checkpointing=cfg["checkpointing"])
    model = RoboPilot(native, **cfg["model"])
    engine_cfg = {
        "train_micro_batch_size_per_gpu": tr["batch"],
        "gradient_accumulation_steps": tr['accumulate'],
        "bf16": {"enabled": True},
        "zero_optimization": {"stage": 2, "reduce_bucket_size": 100000000,
                              "allgather_bucket_size": 100000000},
        "gradient_clipping": 1.0, "zero_allow_untested_optimizer": True,
        "steps_per_print": 100,
    }
    if os.environ.get('CF_OVERLAP','1')=='1':engine_cfg['zero_optimization']['overlap_comm']=True
    optimizer = make_optimizer(model, tr)
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=engine_cfg)
    if not rank and (not args.resume or not (out/"run.json").exists()):
        meta = dict(config=cfg, engine=engine_cfg, ranks=world, steps_per_epoch=sampler.steps)
        if args.tos:
            meta.update(checkpoints=uri(out)+"/checkpoints", resumed_from=str(args.resume_from), resume_tag=args.resume)
            ckpt.mkdir(parents=True, exist_ok=True)

        (out/"run.json").write_text(json.dumps(meta, indent=2))
        if args.tos:
            publish(out/"run.json", ckpt.parent/"run.json")
    if args.resume:
        restored=restore(engine, args.resume_from or ckpt, args.resume)
        assert restored==int(args.resume.split('_')[-1]) and restored==110000
        assert optimizer.state and all(int(v['step'])==restored for v in optimizer.state.values() if 'step' in v)
        log(event="resume", source=str(args.resume_from or ckpt), step=engine.global_steps, destination=uri(out) if args.tos else str(ckpt))
    engine.train()
    start = engine.global_steps
    probe = Startup(model) if start < 3 else None
    total = tr.get('max_steps', tr['epochs']*sampler.steps)
    origin = tr['mixed_start'] if mixed else 0
    if not origin <= start < total:
        raise ValueError((origin, start, total))
    if mixed:
        log(event='sources', original=ds.base_len, counterfactual=len(ds)-ds.base_len, mixed_start=origin)
    log(event="ready", start=start, total=total, dataset=dataset_version, preencoded=cfg.get("preencoded", False),
        learning_rates=[g["lr"] for g in optimizer.param_groups])
    assert sampler.steps==23159 and len(ds)==2223303 and world==24
    assert tuple(g['lr'] for g in optimizer.param_groups)==(1e-4,5e-4,2e-4)
    log(event='cursor',epoch=(start-origin)//sampler.steps,offset=(start-origin)%sampler.steps,adam_step=start,
        source='step_110000',fused_rope=os.environ.get('OPENWAM_FUSED_ROPE'),global_batch=world*tr['batch'])
    stamp=time.monotonic()
    prev=start
    for epoch in range((start-origin)//sampler.steps, (total-origin+sampler.steps-1)//sampler.steps):
        if hasattr(ds, "set_epoch"):
            ds.set_epoch(epoch)
        sampler.epoch = epoch
        sampler.offset = (engine.global_steps-origin) % sampler.steps
        for samples in loader:
            step = engine.global_steps + 1
            if mixed:
                is_cf, rows = zip(*samples)
                samples = list(rows)
                if step <= start + 3 or step % 1000 == 0:
                    count = torch.tensor(sum(is_cf), device=local_rank)
                    dist.all_reduce(count)
                    log(event="batch_sources", update=step, counterfactual=count.item(),
                        original=world*tr["batch"]-count.item())
            # Reproducible diffusion draws across an interruption, unique per GPU.
            torch.manual_seed(tr["seed"] + step*world + rank)
            result = engine(samples)
            values = torch.stack([x.detach().float() for x in result.values()])
            dist.all_reduce(values)
            if not values.isfinite().all():
                raise FloatingPointError(f"nonfinite objective at {step}")
            engine.backward(result["loss"])
            engine.step()
            norm = float(engine.get_global_grad_norm())
            if engine.global_steps != step or engine.skipped_steps or not 0 <= norm < float('inf'):
                raise FloatingPointError(f"invalid update at {step}, norm={norm}")
            if step <= 3 or step % 20 == 0 or (mixed and step <= start + 3):
                metrics = dict(zip(result, (values/world).tolist()))
                now=time.monotonic()
                log(step=step,epoch=epoch,grad_norm=norm,seconds_per_step=(now-stamp)/(step-prev),
                    peak_gib=torch.cuda.max_memory_allocated()/2**30,**metrics,
                    **(probe.verify(step) if probe else {}))
                stamp=now;prev=step
                if step in (start+3,start+40) and not rank:
                    (out/('startup_passed' if step==start+3 else 'startup_measured')).write_text(str(step))
            if step == 2:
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
            if step % tr["save_every"] == 0 or step == total or (args.tos and step == 3 and start == 2):
                tag = save_checkpoint(engine, ckpt)
                log(event="checkpoint", step=step, checkpoint=tag)
                if rank == 0 and not args.tos:
                    after_save(out)
                dist.barrier()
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
    if not rank:
        log(event='finished',step=engine.global_steps)
        flush()
        if (Path(os.environ['LOCAL_RESTORE'])/'metrics.pending').stat().st_size:raise RuntimeError('terminal metrics pending')
        (out/'complete').write_text(str(engine.global_steps))
        if args.tos:ship_metrics(out,engine.global_steps,final=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
