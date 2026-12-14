"""Three-node RoboDojo training, with in-run validation of the first updates."""
import argparse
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", help="DeepSpeed tag under output/checkpoints")
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    import deepspeed
    from .sampling import TrainingRows, WindowSampler
    from .foundation import load_native
    from .model import RoboPilot
    from .startup import Startup, save_checkpoint, restore
    from .retention import after_save
    dist.init_process_group("nccl", timeout=timedelta(minutes=40))
    rank, world = dist.get_rank(), dist.get_world_size()
    cfg = yaml.safe_load(args.config.read_text())
    tr = cfg['training']
    out = args.output
    ckpt = out/'checkpoints'
    if world != 24 or tr['accumulate'] != 1:
        raise ValueError("This launch expects 24 GPUs and a single microbatch/update")
    if not rank:
        out.mkdir(parents=True, exist_ok=bool(args.resume))
    dist.barrier()

    def log(**fields):
        if not rank:
            line = json.dumps(fields, allow_nan=False)
            print(line, flush=True)
            with (out/'metrics.jsonl').open('a') as f:
                f.write(line+'\n')

    ds = TrainingRows()
    sampler = WindowSampler(ds, cfg['sampling'], rank, world, tr['batch'], tr['seed'])
    loader = DataLoader(ds, sampler=sampler, batch_size=tr['batch'], drop_last=True,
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
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=tr['lr'])
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=engine_cfg)
    if not rank and not args.resume:
        meta = dict(config=cfg, engine=engine_cfg, ranks=world, steps_per_epoch=sampler.steps)
        (out/"run.json").write_text(json.dumps(meta, indent=2))
    if args.resume:
        restore(engine, ckpt, args.resume)
    engine.train()
    start = engine.global_steps
    probe = Startup(model) if start < 3 else None
    total = tr['epochs']*sampler.steps
    log(event="ready", start=start, total=total)
    for epoch in range(start//sampler.steps, tr["epochs"]):
        sampler.epoch = epoch
        sampler.offset = engine.global_steps % sampler.steps
        for samples in loader:
            step = engine.global_steps + 1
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
            if step <= 3 or step % 20 == 0:
                metrics = dict(zip(result, (values/world).tolist()))
                log(step=step, epoch=epoch, grad_norm=norm, **metrics,
                    **(probe.verify(step) if probe else {}))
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
            if step % tr["save_every"] == 0 or step == total:
                tag = save_checkpoint(engine, ckpt)
                log(event="checkpoint", step=step, checkpoint=tag)
                if rank == 0:
                    after_save(out)
    if rank == 0:
        from safetensors.torch import save_file
        weights = {k: p.detach().cpu().contiguous() for k,p in model.named_parameters() if p.requires_grad}
        save_file(weights, str(out/"robopilot.safetensors"))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
