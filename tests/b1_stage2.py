"""Continue mlp265-1500 on paired CF and phase-stratified expert windows."""

import argparse
from collections import Counter, defaultdict
from datetime import timedelta
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from b1_mlp265 import ENCODER_PARAMETERS, LearnedTokenInjector
from b1_pure265 import MIXED, SEEDS
from diagnose_b1_place import ROOT, read
from eval_b1_mixed import closed
from report_b1_pure265 import collect, result
from run_b1_mixed import Mixed, STAGES, frozen_consumer
import run_vta_val_baseline as native
from vta_cf_ablation import Experiment
from vta_cf_ablation_data import save, verify_split
from vta_tracks_data import Tracks, VAL_BOOK


BASELINE = ROOT / "experiments/b1-mlp265-OnC6F7o7"
START = BASELINE / "multi/B1/checkpoint_1500.pt"
STEPS = 800
NODES = (200, 400, 600, 800)
SEED = 7331
LR = (5e-5, 2e-5)


def schedule(manifest):
    rng = np.random.default_rng(SEED)
    pairs = manifest["train"]
    order = np.concatenate([rng.permutation(len(pairs))
                            for _ in range((3 * STEPS + len(pairs) - 1) // len(pairs))])[:3 * STEPS]
    quotas = dict(zip(STAGES, (480, 480, 360, 100, 180)))
    experts = []
    pool = defaultdict(list)
    # Guarantee all 442 Train episodes have exposure, then fill the phase quotas.
    for i in rng.permutation(len(manifest["experts"])):
        ep = manifest["experts"][i]
        windows = ep["windows"]
        for phase, times in windows.items():
            pool[phase].extend((ep["task"], ep["demo"], t, phase) for t in times)
        available = sorted(phase for phase in windows if quotas[phase])
        assert available, ep
        phase = str(rng.choice(available))
        experts.append((ep["task"], ep["demo"], int(rng.choice(windows[phase])), phase))
        quotas[phase] -= 1
    covered = set(experts)
    for phase in STAGES:
        fresh = [entry for entry in pool[phase] if entry not in covered]
        assert len(fresh) >= quotas[phase]
        experts.extend(fresh[i] for i in rng.permutation(len(fresh))[:quotas[phase]])
    rng.shuffle(experts)
    assert len(experts) == len(set(experts)) == 2 * STEPS
    return [
        dict(step=step + 1, pairs=order[3 * step:3 * step + 3].tolist(),
             experts=experts[2 * step:2 * step + 2],
             noise_seeds=list(range(17001 + 5 * step, 17006 + 5 * step)))
        for step in range(STEPS)
    ]


def setup(root):
    manifest = read(BASELINE / "manifest.json")
    prior = read(MIXED / "manifest.json")
    manifest["experts"] = prior["experts"]
    assert len(manifest["train"]) == 265 and len(manifest["val"]) == 6
    assert len({p["context"] for p in manifest["train"]}) == 180 and len(prior["experts"]) == 442
    assert START.is_file()
    db = Tracks()
    try:
        verify_split(db)
        for split in ("train", "val"):
            for pair in manifest[split]:
                ids = pair["ids"]
                assert pair["context"] in db.splits[split]["contexts"]
                assert all(i in db.splits[split]["samples"] for i in ids)
                if split == "train":
                    assert all((MIXED / f"cf_latents/{i}.pt").is_file() for i in ids)
        assert {(e["task"], e["demo"]) for e in prior["experts"]} == {
            tuple(e) for e in db.splits["train"]["experts"]}
        assert all([9, demo] in db.splits["val"]["experts"] for demo in VAL_BOOK)
    finally:
        db.close()
    draws = schedule(manifest)
    sampled = [e for row in draws for e in row["experts"]]
    for task, demo, t, _ in sampled:
        assert (MIXED / f"expert_latents/{task}_{demo}_{t}.pt").is_file()
    assert len({(e[0], e[1]) for e in sampled}) == 442
    save(root / "manifest.json", manifest)
    save(root / "schedule.json", draws)
    (root / "cf_latents").symlink_to(MIXED / "cf_latents", target_is_directory=True)
    save(root / "protocol.json", dict(start=str(START), fresh_optimizer=True, optimizer="AdamW",
        learning_rates=LR, warmup=0, weight_decay=.01, gradient_clip=1., max_steps=STEPS,
        fm_denominator=8, cf_denominator=3, effective_batch=8, noise_threshold=.7, lambda_cf=1.,
        trajectory_dropout=0., text=[""], cfg_text=1., cfg_trajectory=1., checkpoints=NODES,
        train_expert_counts=dict(Counter(e[3] for e in sampled)),
        train_book_counts=dict(Counter(e[3] for e in sampled if e[0] == 9)),
        optional_closed_rule="Compared with best of 400/800, one more follow or tied with at least +10 pp median response.",
        split_check="Only Train payloads and locked Val payloads are opened. Split checks are metadata."))
    print("LOCKED", dict(Counter(e[3] for e in sampled)),
          "book", dict(Counter(e[3] for e in sampled if e[0] == 9)), flush=True)


class Stage2(Mixed):
    injector_factory = LearnedTokenInjector
    encoder_parameters = ENCODER_PARAMETERS
    cf_slots = 3
    evaluate_one = Experiment.evaluate_one
    audit = Experiment.audit

    def __init__(self, root, rank, consumer_device=None, out=None):
        super().__init__(root, f"cuda:{rank}", root / "loader" / f"rank{rank}")
        self.out = out or root / "multi/B1"
        self.out.mkdir(parents=True, exist_ok=True)
        self.accum = 4
        self.opt = torch.optim.AdamW(
            [dict(params=params, lr=lr) for params, lr in zip((self.encoder, self.adapter), LR)], weight_decay=.01)
        self.lora_params = sum(p.numel() for p in self.adapter)
        assert not self.opt.state and len(self.lora) == 60
        if consumer_device is not None:
            self.comp = frozen_consumer(self.rt, self.options, consumer_device)
            assert all(not p.requires_grad for p in self.comp.runtime.pipeline.parameters())

    def expert(self, entry):
        task, demo, t, _ = entry
        assert [task, demo] in self.db.splits["train"]["experts"]
        data = torch.load(MIXED / f"expert_latents/{task}_{demo}_{t}.pt",
                          weights_only=True, map_location="cpu")
        return data["z"].to(self.dev), data["q"].to(self.dev), data["uv"].numpy()

    def inputs(self, pair):
        samples, clips = self.cf(pair, "val")
        return clips, samples, None

    def restore(self, path, step, resume=False):
        state = torch.load(path, weights_only=True, map_location="cpu")
        assert state["step"] == step
        self.mod.load_state_dict(state["injector"], strict=True)
        self.lora.load_state_dict(state["video_qv"], strict=True)
        if resume:
            self.opt.load_state_dict(state["optimizer"])
        else:
            assert not self.opt.state

    def store(self, step):
        path = self.root / f"checkpoint_{step:04d}.pt"
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(dict(step=step, source=str(START), injector=self.mod.state_dict(),
                        video_qv=self.lora.state_dict(), optimizer=self.opt.state_dict()), temporary)
        os.link(temporary, path)
        temporary.unlink()

    def monitor(self, step, seed):
        for pair in self.manifest["val"]:
            self.evaluate_one(pair, step, seed, "val", ())


def gradient_norm(params):
    return float(torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in params])))


def train(root):
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 2 and torch.cuda.device_count() == 3
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", timeout=timedelta(minutes=12))
    try:
        job = Stage2(root, rank, "cuda:2" if rank == 0 else None)
        draws = read(root / "schedule.json")
        checkpoints = sorted(root.glob("checkpoint_*.pt"))
        previous = int(checkpoints[-1].stem.split("_")[-1]) if checkpoints else 0
        job.restore(checkpoints[-1] if previous else START, previous or 1500, resume=bool(previous))
        # Diffusion draws are fully seeded locally; avoid augmentation collectives
        # between ranks that process different sample sources and histories.
        if rank == 0:
            with patch.object(dist, "is_initialized", return_value=False):
                job.audit(job.cf(job.manifest["train"][0])[0])
                if previous in NODES:
                    job.monitor(previous, 173)
        dist.barrier()
        start = time.monotonic()
        log = root / f"updates_rank{rank}_{previous:04d}_{time.time_ns()}.jsonl"
        with log.open("x", buffering=1) as stream:
            for slots in draws[previous:]:
                step = slots["step"]
                tick = time.monotonic()
                torch.cuda.reset_peak_memory_stats(job.dev)
                job.opt.zero_grad(set_to_none=True)
                stats = []
                with patch.object(dist, "is_initialized", return_value=False):
                    for i in ((0,) if rank == 0 else (1, 2)):
                        pair = job.manifest["train"][slots["pairs"][i]]
                        value, rec = job.losses(job.cf(pair)[0], slots["noise_seeds"][i], False, "cf")
                        value.backward()
                        stats.append(dict(source="cf", pair_ids=pair["ids"], task=pair["task"], **rec))
                    if rank == 0:
                        for i, entry in enumerate(slots["experts"]):
                            value, rec = job.losses([job.expert(entry)], slots["noise_seeds"][3+i], False, "expert")
                            assert rec["cf"] == 0 and not rec["cf_active"]
                            value.backward()
                            stats.append(dict(source="expert", task=entry[0], demo=entry[1],
                                              t=entry[2], phase=entry[3], **rec))
                assert all(p.grad is not None for p in job.params)
                sizes = [p.numel() for p in job.params]
                flat = torch.cat([p.grad.detach().reshape(-1) for p in job.params]).cpu()
                # Local losses already use the global denominators 8 and 3.
                dist.all_reduce(flat, op=dist.ReduceOp.SUM)
                for param, segment in zip(job.params, flat.to(job.dev).split(sizes), strict=True):
                    param.grad = segment.view_as(param)
                enc, lora = gradient_norm(job.encoder), gradient_norm(job.adapter)
                norm = torch.nn.utils.clip_grad_norm_(job.params, 1., error_if_nonfinite=True)
                if step == previous + 1:
                    assert np.isfinite([enc, lora]).all() and enc > 0 and lora > 0
                job.opt.step()
                torch.cuda.synchronize(job.dev)
                record = dict(step=step, rows=stats, encoder_grad=enc, lora_grad=lora,
                              grad=float(norm), elapsed=time.monotonic()-tick,
                              peak_gib=torch.cuda.max_memory_allocated(job.dev)/2**30)
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                if step == previous + 1:
                    print("OPTIMIZER_COMMIT", rank, step, record, flush=True)
                if step in NODES:
                    if rank == 0:
                        job.store(step)
                        with patch.object(dist, "is_initialized", return_value=False):
                            job.monitor(step, 173)
                    dist.barrier()
        if rank == 0:
            stats = [result(collect(root, step, 173, "val"), step, 173, "val", "stage2") for step in NODES]
            base = max((r for r in stats if r["step"] in (400, 800)),
                       key=lambda r: (r["success"], r["median_pct"]))
            optional = [r for r in stats if r["step"] in (200, 600)
                        and (r["success"] > base["success"] or
                             (r["success"] == base["success"] and r["median_pct"] >= base["median_pct"] + 10))]
            selected = [400, 800]
            if optional:
                selected.append(max(optional, key=lambda r: (r["success"], r["median_pct"]))["step"])
            save(root / "train_done.json", dict(steps=STEPS, primary=stats, closed_steps=sorted(selected),
                                               seconds=time.monotonic()-start))
        job.db.close()
    finally:
        dist.destroy_process_group()


def evaluate(root, mode, episode):
    stage = root / "multi/B1"
    job = Stage2(root, 0, "cuda:1", out=stage)
    if mode == "seeds":
        job.restore(START, 1500)
        job.out = root / "baseline_1500/multi/B1"
        job.out.mkdir(parents=True, exist_ok=True)
        job.audit(job.cf(job.manifest["train"][0])[0])
        for seed in SEEDS[1:]:
            job.monitor(1500, seed)
        job.out = stage
    try:
        for step in read(root / "train_done.json")["closed_steps"]:
            job.restore(root / f"checkpoint_{step:04d}.pt", step)
            if mode == "seeds":
                for seed in SEEDS[1:]:
                    job.monitor(step, seed)
            else:
                with patch.object(native, "SEED", 173):
                    closed(job, step, 1., episode, grasp_panels=True)
    finally:
        job.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("setup", "train", "seeds", "closed"))
    parser.add_argument("--demo", type=int, choices=VAL_BOOK)
    args = parser.parse_args()
    if args.mode == "setup":
        setup(args.root)
    elif args.mode == "train":
        train(args.root)
    else:
        assert args.mode != "closed" or args.demo in VAL_BOOK
        evaluate(args.root, args.mode, args.demo)
