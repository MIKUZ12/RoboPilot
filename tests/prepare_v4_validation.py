"""Fix the expanded validation cohorts and v2-based selection rule before training."""
import json
from pathlib import Path

import h5py
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"experiments/idm-asymmetric-r1"
RUN=BASE/"ft_v4"
PROTOCOL=RUN/"validation_protocol.json"


def read(path):
    return json.loads(path.read_text())


def prepare():
    split=read(BASE/"split.json")
    val=set(map(tuple,split["splits"]["val"]["experts"]))
    parents={(p["task"],p["demo"]):tuple(p["family"]) for p in split["parents"].values()}
    excluded={(5,11),(7,14)}
    excluded_families={parents[p] for p in excluded}
    locked=read(BASE/"zero_diagnosis/panel/independent_val.json")["windows"]
    extra=[]
    for w in locked:
        assert (9,w["episode"]) in val and w["episode"] in (14,22,43)
        extra.append(dict(source="real_demo",task=9,episode=w["episode"],start=w["start"],
                          cohort=w["kind"],family=w["family"],task_start=(w["kind"]=="val_far" and w["episode"]==14)))
    assert len(extra)==6
    tasks=read(ROOT/"dataset/LIBERO-CF64k/dataset.json")["tasks"]
    for task in tasks:
        t=task["task_id"]
        if t==9:
            continue
        path,=(ROOT/"dataset/libero_10").glob("*_"+task["prompt"].replace(" ","_")+"_demo.hdf5")
        with h5py.File(path) as data:
            for task_id,ep in sorted(val):
                if task_id!=t or parents[t,ep] in excluded_families:
                    continue
                act=data[f"data/demo_{ep}/actions"][1:17,6]
                if len(act)==16 and np.all(act<0):
                    extra.append(dict(source="real_demo",task=t,episode=ep,start=0,cohort="multitask_start",
                                      family=list(parents[t,ep]),task_start=True))
                    break
            else:
                raise ValueError(f"No independent opening window in validation task {t}")
    assert sorted(r["task"] for r in extra if r["task_start"])==list(range(10))
    parent=read(BASE/"ft_v2/val_1100.json")["groups"]
    panel=read(BASE/"zero_diagnosis/panel/results.json")["rows"]
    crosses=[r for r in panel if r["kind"]=="val_cross" and r["model"]=="v2" and r["episode"] in (14,22,43)]
    reference_timing=float(np.mean([abs(r["predicted_first_sustained_close"]-r["first_gt_close_in_window"]) for r in crosses]))
    z=parent["all"]["mae"][2]; closed=parent["closed"]["gripper"]; crossing=parent["designated_closing"]["gripper"]
    opened=parent["open"]["false_close_steps"]/parent["open"]["open_steps"]
    record=dict(locked_book_episodes=[14,22,43],extra=extra,excluded_cross_task_families=sorted(map(list,excluded_families)),
                original_panel=str(BASE/"ft60/val_panel.json"),selected_v2_reference=str(BASE/"ft_v2/val_1100.json"),
                limits=dict(z=z+.002,open_fpr=opened+.025,closed=closed+.02,crossing=crossing+.02,
                            timing_mae=reference_timing+1.0,book_first_errors=1,multitask_first_errors=4),
                selection="Retain both original majority signs and original four Val measures within the prespecified overnight material-change margins of selected v2. At most 1/3 book and 4/10 multitask openings may predict closed at step zero. All three contact windows must close, without sustained premature closure, and mean absolute timing error may rise by at most one 20Hz control step versus selected v2. Among passing checkpoints rank by worst first-error rate across the two opening cohorts, then whole opening-block false-close rate across the two cohorts (equal cohort weight), contact timing MAE, original four-metric score, and earliest update. If all fail, prefer noncollapsed signs, fewer failed checks, then that same order. A fallback is flagged diagnostic only.",
                budget="1200 optimizer updates with the paired v2 budget prefix. Through update 500, keep the recorded validation and weight snapshots every 50 updates and optimizer saves every 100 updates. Resume from update 500. Next validate and save both weights and optimizer at updates 600, 800, 1000 and 1200.")
    RUN.mkdir(exist_ok=True,parents=True)
    if PROTOCOL.exists() and read(PROTOCOL)!=record:
        raise ValueError("Existing locked selection protocol differs")
    PROTOCOL.write_text(json.dumps(record,indent=2)+"\n")
    print(PROTOCOL, [(s["task"],s["episode"]) for s in extra if s["task_start"]],record["limits"])


if __name__=="__main__":
    prepare()
