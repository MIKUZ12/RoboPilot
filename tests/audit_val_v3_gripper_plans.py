"""Compare closed-loop gripper commands with the retained and discarded parts of v3 plans."""
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from idm_book_data import RAW, ROOT, write_json


BASE = ROOT / "experiments/idm-asymmetric-r1"
OUT = BASE / "val_v3_handoff"
DEMOS = (14, 22, 43)
CLASSES = ("prefix", "boundary", "tail", "none")


def first_pair(commands, start=0):
    c = np.asarray(commands) > 0
    hits = np.flatnonzero(c[start:-1] & c[start+1:])
    return start + int(hits[0]) if hits.size else None


def category(onset, length):
    if onset is None:
        return "none"
    if onset+1 < length:
        return "prefix"
    return "boundary" if onset == length-1 else "tail"


def counts(rows):
    result = Counter(r["class"] for r in rows)
    return {key: result[key] for key in CLASSES}


def summarize_case(demo, stride, truth):
    sim = json.loads((OUT/f"stride_{stride}/sim_{demo}_v3.json").read_text())
    assert sim["demo"] == demo and sim["arm"] == "v3"
    expert = first_pair(truth)
    assert expert is not None and np.all(truth[expert:] > 0)
    chunks = sim["chunks"]
    actions = np.concatenate([np.asarray(c["actions"])[:,-1] for c in chunks])[:sim["steps"]]
    assert len(actions) == sim["steps"] and chunks[0]["j"] == 0
    rows = []
    for c in chunks[1:]:
        j = c["j"]
        planned = np.asarray(c["full_gripper_plan"])
        n = c["executed_steps"]
        assert c["source"] == "v3" and planned.shape == (16,) and 0 < n <= stride
        np.testing.assert_array_equal(planned[:n],actions[j:j+n])
        k = first_pair(planned)
        when = j+k if k is not None else None
        realized = None if when is None or when+1>=len(actions) else bool(np.all(actions[when:when+2]>0))
        rows.append(dict(j=j, executed=n, plan_first_local=k, plan_first_abs=when,
                         positive_steps_full=int((planned>0).sum()),
                         positive_steps_executed=int((planned[:n]>0).sum()),
                         planned_pair_realized_at_forecast_time=realized, **{"class":category(k,n)}))
    assert [r["j"] for r in rows] == list(range(3,len(actions),stride))
    for row,nxt in zip(rows,rows[1:]):
        old,new = row["plan_first_abs"],nxt["plan_first_abs"]
        row["next_forecast_abs"] = new
        row["next_shift_controls"] = None if old is None or new is None else new-old
    model = first_pair(actions)
    model_during_expert_close = first_pair(actions,start=expert)
    near = [r for r in rows if expert-16 <= r["j"] < expert+16]
    due = [r for r in rows if expert <= r["j"] < expert+16]
    stop = len(actions) if model_during_expert_close is None else model_during_expert_close
    overdue = [r for r in rows if expert<=r["j"]<stop]
    predicted_late = [r for r in overdue if r["class"]=="tail"]
    chains = []
    for i,r in enumerate(rows):
        if r["class"] != "tail": continue
        if i and rows[i-1]["class"] == "tail" and rows[i-1]["plan_first_abs"] < r["plan_first_abs"]:
            continue
        run = [r]
        for nxt in rows[i+1:]:
            if nxt["class"] != "tail" or nxt["plan_first_abs"] <= run[-1]["plan_first_abs"]: break
            run.append(nxt)
        if len(run)>=2:
            chains.append(dict(origins=[x["j"] for x in run],forecast_abs=[x["plan_first_abs"] for x in run],
                               has_unmet_expert_close=any(expert<=x["j"]<stop for x in run),
                               forecast_realized=[x["planned_pair_realized_at_forecast_time"] for x in run],
                               next=rows[i+len(run)] if i+len(run)<len(rows) else None))
    return dict(demo=demo,stride=stride,expert_close=expert,model_first=model,
                model_first_during_expert_close=model_during_expert_close,
                near_halfopen=[expert-16,expert+16],near_counts=counts(near),near_plans=near,
                due_16_counts=counts(due),awaiting_close_range=[expert,stop],
                awaiting_close_counts=counts(overdue),awaiting_close_plans=overdue,
                actual_positive_in_first_expert_closed_16=int((actions[expert:expert+16]>0).sum()),
                overdue_tail_forecasts_missed_at_original_time=sum(r["planned_pair_realized_at_forecast_time"] is False for r in predicted_late),
                overdue_tail_forecasts_past_recording=sum(r["planned_pair_realized_at_forecast_time"] is None for r in predicted_late),
                consecutive_tail_with_later_forecasts=chains,all_counts=counts(rows),all_plans=rows)


def report(cases):
    lines = ["# v3 完整夹爪计划与实际执行前缀","",
             "只取锁定 Val 演示 14、22、43，从观测 3 由 v3 接管。正值连续两步定义为持续闭指令。三条专家演示从首次持续闭指令起，一直保持闭爪标签到记录结束。","",
             "下表以每块最早的一对连续正值分类。前缀表示两步均执行，跨界表示仅第一步执行，仅尾表示两步均在丢弃部分，无表示整块 16 步没有持续闭指令。计划截断后下一次重观测可以改变预测。","",
             "| 步长 | 演示 | 专家首闭 | 全轨实际首闭 | 专家闭期内实际首对的起点 | 接触附近块数 | 附近前缀/跨界/仅尾/无 | 已到期仍等待的块数 | 等待期间前缀/跨界/仅尾/无 |",
             "|---|---|---:|---:|---:|---:|---|---:|---|"]
    def desc(c): return "/".join(str(c[k]) for k in CLASSES)
    for r in cases:
        nc, oc = r["near_counts"],r["awaiting_close_counts"]
        first = r["model_first"]
        due = r["model_first_during_expert_close"]
        lines.append(f"| {r['stride']} | {r['demo']} | {r['expert_close']} | {first if first is not None else '无'} | {due if due is not None else '无'} | {sum(nc.values())} | {desc(nc)} | {sum(oc.values())} | {desc(oc)} |")
    lines += ["","接触附近以专家首闭控制步 g 为中心，块起点在 [g−16,g+16) 内。等待期间的块起点在 [g,首次实际连续两正值的起点) 内；如专家已闭后一直没有持续闭爪，则到轨迹结束。两种区间分开统计。","",
              "每格为“块起点 → 首次计划绝对闭爪步”。尾、界、执分别指仅尾、跨界和前缀。整块无持续闭指令记为‘无’。","",
              "| 步长 | 演示 | 接触附近重规划序列 |","|---|---|---|"]
    label={"prefix":"执","boundary":"界","tail":"尾","none":"无"}
    for r in cases:
        vals=[f"{x['j']}→"+(str(x["plan_first_abs"]) if x["plan_first_abs"] is not None else "")+label[x["class"]] for x in r["near_plans"]]
        lines.append(f"| {r['stride']} | {r['demo']} | {'，'.join(vals)} |")
    late=[r for r in cases if r["stride"]<16 and r["awaiting_close_plans"]]
    if late:
        lines += ["","### 到期后仍等待首次持续闭爪的情形","",
                  "| 步长 / 演示 | 等待期间计划（块起点→首次持续闭步） | 仅尾预告原定两步实际未闭 / 可比较的仅尾预告 |",
                  "|---|---|---:|"]
        for r in late:
            vals=[f"{x['j']}→"+(str(x["plan_first_abs"]) if x["plan_first_abs"] is not None else "")+label[x["class"]] for x in r["awaiting_close_plans"]]
            observed = r["awaiting_close_counts"]["tail"]-r["overdue_tail_forecasts_past_recording"]
            count = f"{r['overdue_tail_forecasts_missed_at_original_time']}/{observed}" if observed else "—"
            lines.append(f"| {r['stride']} / {r['demo']} | {'，'.join(vals)} | {count} |")
    lines.extend(["","前缀长度按该块真实执行步数计算。演示结束时可能比设定步长更短，超出记录的预测标记为不可核验。逐块原始 16 步连续预测及实际执行动作保存在各步长的 sim JSON。下列审计记录另列每一次未执行计划是否在原定绝对时刻真正闭爪、下一块的更新位置，以及连续两块及以上仅在尾部预测且闭合绝对时刻严格推后的所有序列。[结构化审计](gripper_plans.json)",""])
    return "\n".join(lines)


def main():
    locked=json.loads((BASE/"zero_diagnosis/panel/independent_val.json").read_text())["windows"]
    assert set(DEMOS)=={r["episode"] for r in locked if r["task"]==9}
    with h5py.File(RAW) as f:
        truth={i:f[f"data/demo_{i}/actions"][1:,6] for i in DEMOS}
    cases = [summarize_case(i,s,truth[i]) for s in (4,8,16) for i in DEMOS]
    write_json("gripper_plans.json",dict(definition_classes=CLASSES,cases=cases),OUT)
    (OUT/"gripper_plans.md").write_text(report(cases))


if __name__ == "__main__":
    main()
