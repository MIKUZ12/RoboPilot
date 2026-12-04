"""Read-only stage2 phase intervention and fixed-clock comparison on locked Val."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from b1_stage2 import Stage2
from eval_b1_mixed import closed
from idm_book_data import ROOT
import run_vta_val_baseline as native
from vta_val_reference import check_val


SOURCE = ROOT / "experiments/b1-stage2-7woDs2Ez"
WORKERS = {
    0: (("phase", 14), ("phase", 22), ("fixed", 43)),
    1: (("phase", 43), ("fixed", 14), ("fixed", 22)),
}


def run(root, worker):
    jobs = WORKERS[worker]
    for _, demo in jobs:
        check_val(demo)
    local = root / f"worker{worker}"
    local.mkdir(exist_ok=True)
    manifest = local / "manifest.json"
    if not manifest.exists():
        manifest.symlink_to(SOURCE / "manifest.json")
    job = Stage2(local, 0, f"cuda:{torch.cuda.device_count()-1}")
    try:
        for route, demo in jobs:
            step = 400 if route == "phase" else 600
            job.restore(SOURCE/f"checkpoint_{step:04d}.pt",step)
            job.mod.eval().requires_grad_(False)
            job.lora.eval().requires_grad_(False)
            assert not any(p.requires_grad for p in job.rt.pipeline.parameters())
            assert not any(p.requires_grad for p in job.comp.runtime.pipeline.parameters())
            job.root = root / route
            cap = 48 if route == "phase" else None
            with torch.inference_mode(), patch.object(native, "SEED", 173):
                closed(job,step,1.,demo,phase_window=cap)
    finally:
        job.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("worker", type=int, choices=tuple(WORKERS))
    args = parser.parse_args()
    run(args.root,args.worker)
