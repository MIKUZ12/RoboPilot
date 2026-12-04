"""Aggregate complete paired LIBERO-10 Val rollouts."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from diagnose_b1_place import read
from idm_book_data import write_json
from libero10_val_cases import STAGE2
from libero10_val_trace import FAILURES
from report_b1_pure265 import collect, result, written_csv
from run_libero10_val import CHECKPOINTS, cases, route_path


def report(root):
    panel=cases(root)
    expert={(r["task"],r["demo"]):r for r in read(root/"expert_replay.json")}
    rows=[read(route_path(root,step,c,"tracked")/"metrics.json") for step in CHECKPOINTS for c in panel]
    zeros=[read(route_path(root,600,c,"zero")/"metrics.json") for c in read(root/"zero_manifest.json")["cases"]]
    assert len(rows)==60 and len(expert)==30
    per_demo=[]
    for r in rows+zeros:
        ref=expert[r["task"],r["demo"]]
        assert r["deadline"]==r["expert_steps"]+160
        assert r["steps"]<=r["deadline"] if r["success"] else r["steps"]==r["deadline"],r
        per_demo.append(dict(task=r["task"],demo=r["demo"],step=r["checkpoint"],route=r["route"],
            success=r["success"],steps=r["steps"],expert_steps=r["expert_steps"],ratio=r["steps"]/r["expert_steps"],
            expert_recorded_success=ref["recorded_first_success"],expert_replay_success=ref["replay_first_success"],
            collision=r["collision"],peak_force_n=r["peak_force_n"],touched=r["touched"],lifted=r["lifted"],
            failure=r["failure"],goal_details=json.dumps(r["goals"],ensure_ascii=False),panel=r["panel"]))
    written_csv(root/"episodes.csv",per_demo)
    table=[]
    scores={}
    for step in CHECKPOINTS:
        success_sets=[]
        for seed in (173,271,409):
            path=root/"cf600" if step==600 and seed!=173 else STAGE2
            data=collect(path,step,seed,"val")
            success_sets.append({tuple(r["ids"]) for r in data if r["follow"]})
            table.append(result(data,step,seed,"val","stage2"))
        scores[step]=dict(follows=[len(s) for s in success_sets],common=len(set.intersection(*success_sets)))
    written_csv(root/"cf_seeds.csv",table)
    by_task=[]
    for task in range(10):
        for step in CHECKPOINTS:
            data=[r for r in rows if (r["task"],r["checkpoint"])==(task,step)]
            assert len(data)==3
            wins=[r for r in data if r["success"]]
            failed=Counter(r["failure"] for r in data if r["failure"] is not None)
            main=sorted(k for k,v in failed.items() if v==max(failed.values()))
            example=next((r["panel"] for r in data if r["failure"] in main),None)
            by_task.append(dict(task=task,step=step,successes=len(wins),trials=len(data),
                mean_steps=float(np.mean([r["steps"] for r in wins])) if wins else None,
                mean_ratio=float(np.mean([r["steps"]/r["expert_steps"] for r in wins])) if wins else None,
                collisions=sum(r["collision"] for r in data),max_force=max(r["peak_force_n"] for r in data),
                touched=sum(r["touched"] for r in data),lifted=sum(r["lifted"] for r in data),
                failures=dict(failed),primary_failure=main,example_panel=example))
    written_csv(root/"per_task.csv",by_task)
    totals={step:dict(cf=scores[step],
                 successes=sum(r["success"] for r in rows if r["checkpoint"]==step),
                 collisions=sum(r["collision"] for r in rows if r["checkpoint"]==step),
                 failure_counts=dict(Counter(r["failure"] for r in rows if r["checkpoint"]==step and not r["success"])))
            for step in CHECKPOINTS}
    zero=dict(n=len(zeros),success=sum(x["success"] for x in zeros),
              cases=[{k:x[k] for k in ("task","demo","steps","success","failure","panel")} for x in zeros])
    summary=dict(checkpoints=totals,zero=zero,expert_replay_failures=[r for r in expert.values()
                                                                   if r["replay_first_success"] is None])
    write_json("summary.json",summary,root)
    names={c["task"]:c["name"] for c in panel}
    def score(r):
        mean=r["mean_steps"]
        return (f"{r['successes']}/3 / {mean:.1f} / {r['mean_ratio']:.2f}×"
                if mean is not None else "0/3 / — / —")
    def failure(r):
        return "、".join(FAILURES[k] for k in r["primary_failure"]) or "—"
    lines=["# LIBERO-10 全任务 Val 闭环摸底","","固定时钟、每 16 步重观测、seed 173、双 CFG 为 1、空文本、冻结 A。"
           "抓书复用原固定时钟闭环。成功由环境判定。平均步数和专家步数比以成功轨迹为分母。","",
           "| 任务 | 400 成功 / 步数 / 专家比 | 600 成功 / 步数 / 专家比 | 400 / 600 碰撞数及峰值 N | 400 / 600 主要失败 |",
           "|---|---|---|---|---|"]
    for a,b in zip(by_task[::2],by_task[1::2],strict=True):
        lines.append(f"| {a['task']} {names[a['task']]} | {score(a)} | {score(b)} | "
                     f"{a['collisions']}/3 ({a['max_force']:.1f}) / {b['collisions']}/3 ({b['max_force']:.1f}) | "
                     f"{failure(a)} / {failure(b)} |")
    lines+=["","## 反事实与零轨迹","",
            f"- 400 三种子跟随 {scores[400]['follows']}，共同 {scores[400]['common']}/6。",
            f"- 600 三种子跟随 {scores[600]['follows']}，共同 {scores[600]['common']}/6。",
            f"- 600 成功样本配对，{zero['n']}/{zero['n']} 有轨迹 → {zero['success']}/{zero['n']} 零轨迹。",
            "","## 典型失败拼图",""]
    for r in by_task:
        if r["example_panel"]:
            lines.append(f"- [阶段 {r['step']} Task {r['task']}，{failure(r)}]({r['example_panel']})")
    (root/"report.md").write_text("\n".join(lines)+"\n")
    print(summary,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    report(parser.parse_args().root)
