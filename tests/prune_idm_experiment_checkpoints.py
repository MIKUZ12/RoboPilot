"""Retire published, superseded snapshots of the four local IDM experiments."""
import argparse
import json
from pathlib import Path
import re
import time

import torch

BASE=Path(__file__).resolve().parents[2]/"experiments/idm-asymmetric-r1"
NAMES=("ft60","ft_v2","ft_v3","ft_v4")
PATTERN=re.compile(r"action_expert_step_(\d+)\.pt")


def prune(name):
    run=BASE/name
    h=json.loads((run/"history.json").read_text())
    last=h["validation"][-1]["step"]
    selected=h["best_step"]
    published={v["step"] for v in h["validation"]}
    snapshots={int(m[1]):p for p in run.glob("action_expert_step_*.pt")
               if p.is_file() and not p.is_symlink() and (m:=PATTERN.fullmatch(p.name))}
    if selected is None:
        return
    keep={selected,last}
    if name=="ft_v2":
        keep.add(1200)  # Matched-budget reference for the v4 experiment.
    optimizer=run/"optimizer_latest.pt"
    if optimizer.is_file():
        keep.add(int(torch.load(optimizer,weights_only=True,map_location="cpu",mmap=True)["step"]))
    if not keep.issubset(snapshots):
        raise RuntimeError(f"Expected retained checkpoints are missing in {name}: {keep-set(snapshots)}")
    removed=[]
    for step,path in sorted(snapshots.items()):
        if step not in published or step in keep or step>=last:
            continue
        stat=path.stat()
        if stat.st_nlink!=1:
            continue
        path.unlink()
        removed.append(dict(name=path.name,allocated_bytes=stat.st_blocks*512))
    record=dict(time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),run=name,
                last_validation=last,selected=selected,retained_steps=sorted(keep),removed=removed)
    with (BASE/"ft_v4"/"checkpoint_cleanup.jsonl").open("a") as log:
        log.write(json.dumps(record)+"\n")
    print(name, "removed",len(removed),"GiB",round(sum(r["allocated_bytes"] for r in removed)/2**30,2),
          "retained",sorted(keep),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--watch-v4",action="store_true")
    args=ap.parse_args()
    for name in NAMES:
        prune(name)
    if args.watch_v4:
        last=json.loads((BASE/"ft_v4/history.json").read_text())["validation"][-1]["step"]
        while True:
            h=json.loads((BASE/"ft_v4/history.json").read_text())
            current=h["validation"][-1]["step"]
            if current>last:
                prune("ft_v4")
                last=current
            if h["status"]=="complete":
                break
            time.sleep(15)
