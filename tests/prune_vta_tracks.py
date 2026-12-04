"""Remove only dominated trajectory-adapter checkpoints after their Val scores exist."""
import argparse
import json
from pathlib import Path


def prune(root):
    checkpoints={int(p.stem[4:]):p for p in root.glob("step*.pt") if p.stem[4:].isdigit()}
    if not checkpoints:return
    last=max(checkpoints)
    decision=root/"decision.json"
    if decision.is_file():
        keep={json.loads(decision.read_text())["step"]}
        # This one paired diagnostic holds a reference to the terminal Stage 1 checkpoint.
        if root.name=="stage1" and not (root/"paired_flow_600.json").exists():keep.add(600)
    else:
        rows=[json.loads(p.read_text()) for p in root.glob("val_*_1/metrics.json")]
        rows=sorted((r for r in rows if r["step"]>0),key=lambda r:r["step"])
        if not rows:return
        # Same ordering and stable tie-break as the registered selection.
        best=max(rows,key=lambda r:(r["following"],min(r["external"],r["wrist"]),max(-1,min(1,r["median_ratio"]))))
        keep={best['step'],last} | (set(checkpoints)-{r['step'] for r in rows})
    freed=0;removed=[]
    for step,p in checkpoints.items():
        if step not in keep:
            freed+=p.stat().st_size
            p.unlink()
            removed.append(step)
    if removed:
        with (root/"checkpoint_cleanup.jsonl").open("a") as f:
            f.write(json.dumps(dict(removed=sorted(removed),retained=sorted(keep),bytes=freed))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument('stage',type=int,choices=(1,2));args=p.parse_args()
    prune(Path(__file__).resolve().parents[2]/f'experiments/vta-eef-trajectory/stage{args.stage}')
