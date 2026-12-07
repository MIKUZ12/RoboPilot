"""Expand sealed Train Expert motion using real OSC replay, without fork pairing."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sqlite3

from v21_reverse_pilot import run_group, save
from wan_robomaster_v0_data import split


def select(index, count):
    train = set(map(tuple,split("train")["experts"]))
    with sqlite3.connect(f"file:{index}?mode=ro",uri=True) as db:
        episodes = {rid: json.loads(record) for rid,record in db.execute(
            "SELECT id,record FROM episode WHERE source='expert'")}
        rows = db.execute("""SELECT episode_id,mode,object_id,start,end FROM operation
                            WHERE pool IN ('D1','D2') ORDER BY episode_id,mode,object_id,start,end""").fetchall()
    longest = {}
    active = None
    for rid,mode,obj,s,e in rows:
        key = rid,mode,obj
        if active is not None and active[:3] == key and s < active[4]:
            active = (*key,active[3],max(e,active[4]))
        else:
            active = (*key,s,e)
        _,_,_,lo,hi = active
        if key[:2] not in longest or hi-lo > longest[key[:2]][0]:
            longest[key[:2]] = hi-lo,(obj,lo,hi)
    task_mode = defaultdict(list)
    for (rid,mode),(steps,(obj,s,e)) in longest.items():
        r = episodes[rid]
        assert (r["task"],r["episode"]) in train
        task_mode[r["task"],mode].append((steps,rid,obj,s,e))
    for items in task_mode.values():
        items.sort(key=lambda x:(-x[0],x[1]))
    cases = []
    used = set()
    while len(cases) < count:
        before = len(cases)
        for task,mode in sorted(task_mode):
            items = task_mode[task,mode]
            while items and items[0][1] in used:
                items.pop(0)
            if not items:
                continue
            steps,rid,obj,s,e = items.pop(0)
            used.add(rid)
            r = episodes[rid]
            cases.append(dict(row=r,t=e,kind="R3" if mode=="MOVE_CLOSED" else "R2",object=obj,
                              folder=f"task{task}_demo{r['episode']}_{mode}_{s}_{e}",
                              reference_steps=steps,directions=(-1,)))
            if len(cases) == count:
                break
        if len(cases) == before:
            break
    return cases


def repeat_bounded(previous, count):
    grouped = defaultdict(list)
    for case in json.loads((previous/"planned.json").read_text()):
        path = previous/case["folder"]/"attempt.json"
        if not path.exists():
            continue
        attempt = json.loads(path.read_text())
        if any(b["quality_pass"] for b in attempt["branches"]) or case["reference_steps"] < 32:
            continue
        r = case["row"]
        grouped[r["task"],case["kind"]].append(case)
    selected=[]
    while len(selected)<count:
        before=len(selected)
        for key in sorted(grouped):
            if grouped[key]:
                case=grouped[key].pop(0)
                selected.append(case|dict(t=case["t"]-4,reference_steps=case["reference_steps"]-10,
                                          warm_prefix=12,original_attempt=case["folder"]))
            if len(selected)==count:
                break
        if len(selected)==before:
            break
    return selected


def main(index,out,count,devices,retry=None):
    out.mkdir(parents=True,exist_ok=True)
    cases = repeat_bounded(retry,count) if retry else select(index,count)
    save(out/"planned.json",cases)
    groups = [[(out,x,dev) for x in cases[i::len(devices)]] for i,dev in enumerate(devices)]
    print(f"Executing {len(cases)} distinct Train episodes with {len(devices)} EGL workers",flush=True)
    with ProcessPoolExecutor(max_workers=len(devices),mp_context=mp.get_context("spawn")) as p:
        attempts = [r for group in p.map(run_group,groups) for r in group]
    accepted = [dict(row=r["row"],task=r["task"],episode=r["episode"],kind=r["kind"],object=r["object"],**b)
                for r in attempts for b in r["branches"] if b["quality_pass"]]
    save(out/"replay_manifest.json",dict(split="Train",attempts=attempts,accepted=accepted,
         status_counts=Counter(x["status"] for x in attempts),new_physical_complete=sum(b["steps"]-15 for b in accepted)))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("index",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--count",type=int,default=240)
    p.add_argument("--devices",type=int,nargs="+",required=True)
    p.add_argument("--retry",type=Path)
    x=p.parse_args()
    main(x.index,x.out,x.count,x.devices,x.retry)
