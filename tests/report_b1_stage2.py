"""Verify Stage 2 exposure, score locked Val, and issue a hard-stop decision."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from b1_stage2 import BASELINE, NODES, SEEDS, STEPS
from diagnose_b1_place import ROOT, read
from idm_book_data import Demo, write_json
from idm_book_sim import make_env
from report_b1_pure265 import collect, result, written_csv
from report_mlp265_grasp import expert_reference, measure
from vta_tracks_data import VAL_BOOK


EARLY = ROOT / "experiments/mlp265-grasp-lmqZtOxP"


def audit_training(root):
    manifest, schedule = (read(root / file) for file in ("manifest.json", "schedule.json"))
    ranks = []
    for rank in range(2):
        records = {}
        for path in sorted(root.glob(f"updates_rank{rank}_*.jsonl")):
            with path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    records[row["step"]] = row
        assert set(records) == set(range(1, STEPS+1))
        ranks.append(records)
    updates = []
    pairs, active, experts, book = Counter(), Counter(), Counter(), Counter()
    for slots in schedule:
        step = slots["step"]
        records = [rank[step] for rank in ranks]
        rows = [r for rec in records for r in rec["rows"]]
        cf = [r for r in rows if r["source"] == "cf"]
        ex = [r for r in rows if r["source"] == "expert"]
        assert len(cf) == 3 and len(ex) == 2 and not any(r["drop"] for r in rows)
        assert [r["pair_ids"] for r in cf] == [manifest["train"][i]["ids"] for i in slots["pairs"]]
        assert [[r[k] for k in ("task", "demo", "t", "phase")] for r in ex] == slots["experts"]
        assert all(not r["cf_active"] and r["cf"] == 0. for r in ex)
        assert all(r["cf_active"] == (r["sigma"] >= .7) for r in cf)
        for r in cf:
            key = tuple(r["pair_ids"])
            pairs[key] += 1
            active[key] += int(r["cf_active"])
        experts.update(r["phase"] for r in ex)
        book.update(r["phase"] for r in ex if r["task"] == 9)
        fm = (2*sum(r["fm"] for r in cf) + sum(r["fm"] for r in ex)) / 8
        differential = sum(r["cf"] for r in cf) / 3
        updates.append(dict(step=step, fm=fm, cf_slot_loss=differential, total=fm+differential,
                            encoder_grad=records[0]["encoder_grad"], lora_grad=records[0]["lora_grad"],
                            seconds=max(r["elapsed"] for r in records),
                            peak_gib=max(r["peak_gib"] for r in records)))
    written_csv(root / "training.csv", updates)
    written_csv(root / "cf_exposures.csv", [
        dict(task=p["task"], context=p["context"], first=p["ids"][0], second=p["ids"][1],
             visits=pairs[tuple(p["ids"])], active=active[tuple(p["ids"])]) for p in manifest["train"]])
    telemetry = dict(expert_counts=dict(experts), book_counts=dict(book),
                     total_cf=sum(pairs.values()), active_cf=sum(active.values()),
                     seconds=sum(r["seconds"] for r in updates), peak_gib=max(r["peak_gib"] for r in updates))
    write_json("telemetry.json", telemetry, root)
    return updates, telemetry


def eval_paths(root, arm, step, seed):
    if arm == "stage2":
        return root
    return root / "baseline_1500" if step == 1500 and seed != 173 else BASELINE


def paired_scores(root, nodes):
    aggregates, pairs, common = [], [], {}
    for arm, steps in (("mlp265", (1500, 2000)), ("stage2", NODES)):
        for step in steps:
            sets = []
            for seed in SEEDS if arm == "mlp265" or step in nodes else (173,):
                rows = collect(eval_paths(root, arm, step, seed), step, seed, "val")
                sets.append({tuple(r["ids"]) for r in rows if r["follow"]})
                aggregates.append(result(rows, step, seed, "val", arm))
                for row in rows:
                    flow = [r["response"] for r in row["wrist_flow"]]
                    pairs.append(dict(arm=arm, step=step, seed=seed, task=row["task"], context=row["context"],
                                      first=row["ids"][0], second=row["ids"][1], followed=row["follow"],
                                      response_pct=100*row["response"], cos=row["direction_cos"],
                                      gt_cos_a=row["own_cos"][0], gt_cos_b=row["own_cos"][1],
                                      wrist_flow=float(np.mean(flow)) if flow else None,
                                      pure_pct=100*row["pure"]["response"], montage=row["montage"]))
            if len(sets) == 3:
                common[arm, step] = len(set.intersection(*sets))
    written_csv(root / "val_summary.csv", aggregates)
    written_csv(root / "val_pairs.csv", pairs)
    return aggregates, common


def single_panel(path, demo):
    if demo not in (14, 22):
        return dict(external_flow=None, wrist_flow=None, real_close_steps=None,
                    generated_close_steps=None, panel=None)
    matches = sorted(path.glob("*t032.json"))
    assert len(matches) == 1, (path, matches)
    panel = read(matches[0])
    close = {name: [32+i+1 for i, a in enumerate(row["steps"]) if a[-1] > 0]
             for name, row in panel["info"].items()}
    return dict(external_flow=panel["flow"]["external"]["projection"],
                wrist_flow=panel["flow"]["wrist"]["projection"],
                real_close_steps=close["real_future"], generated_close_steps=close["generated_future"],
                panel=str(matches[0].with_suffix(".jpg")))


def closure(root, steps):
    output = []
    for episode in VAL_BOOK:
        expert_reference(root, episode)
        data = read(root / f"expert_grasp_geometry_demo{episode}.json")
        expert_t = data["close"]
        ref = next(m for m in data["moments"] if m["t"] == expert_t)
        prior = {r["checkpoint"]: r for r in read(EARLY / f"grasp_geometry_demo{episode}.json")}
        demo, env = Demo(episode), make_env()
        try:
            for arm, step in [("mlp265",1500),("mlp265",2000)]+[("stage2",n) for n in steps]:
                source = BASELINE if step == 2000 else EARLY if step == 1500 else root
                path = source / f"closed/{step:04d}/cfg1/demo{episode}"
                geometry = prior[step] if arm == "mlp265" else measure(demo, env, path)
                if arm == "stage2":
                    write_json(f"geometry_{step}_demo{episode}.json", geometry, root)
                t_close = geometry["first_close"]
                current = geometry["trajectory"][expert_t] if expert_t < len(geometry["trajectory"]) else None
                metrics = read(path / "metrics.json")
                if step == 2000 and episode == 22:
                    path = EARLY / "panel_replay/closed/2000/cfg1/demo22"
                output.append(dict(arm=arm, step=step, demo=episode,
                    grasp=geometry["grasp"], place=geometry["place"], first_bilateral_lift=geometry["first_lift"],
                    collision=geometry["collision"], peak_force_n=geometry["peak_force_n"],
                    height_cm=geometry["height_cm"], book_min_xy_cm=metrics["book_min_xy_cm"],
                    controls=geometry["checkpoints_time"], first_close=t_close, expert_close=expert_t,
                    closure_step_error=None if t_close is None else t_close-expert_t,
                    pad_height_error_cm=None if current is None else current["pad_world_z_cm"]-ref["pad_world_z_cm"],
                    pad_height_rel_book_error_cm=None if current is None else
                        current["pad_minus_book_xyz_cm"][2]-ref["pad_minus_book_xyz_cm"][2],
                    finger_width_mm=None if current is None else current["width_mm"],
                    expert_finger_width_mm=ref["width_mm"], **single_panel(path, episode)))
        finally:
            env.close()
    written_csv(root / "closed.csv", output)
    write_json("closed.json", output, root)
    return output


def decide(scores, common, closed, nodes):
    options = []
    for step in nodes:
        rows = sorted((r for r in scores if r["arm"] == "stage2" and r["step"] == step),
                      key=lambda r: r["seed"])
        follows = [r["success"] for r in rows]
        sim = [r for r in closed if r["arm"] == "stage2" and r["step"] == step]
        times = [r["closure_step_error"] for r in sim]
        heights = [r["pad_height_error_cm"] for r in sim]
        grasp = sum(r["grasp"] for r in sim)
        in_time = (sum(v is not None and abs(v) <= 8 for v in times) >= 2 and
                   all(v is None or v >= -8 for v in times))
        low_height = (all(v is not None for v in heights) and
                      float(np.median(np.abs(heights))) <= 3.)
        wrist_negative = all(r["wrist_flow"] is not None and r["wrist_flow"] < 0 for r in sim if r["demo"] in (14,22))
        robust = follows[0] >= 5 and min(follows) >= 4
        go = robust and grasp >= 2 and in_time and low_height
        switch = (follows[0] >= 5 and in_time and grasp < 2 and wrist_negative and
                  sum(v is not None and v >= 4 for v in heights) >= 2)
        options.append(dict(step=step, following=follows, common=common["stage2",step],
            median_pct=rows[0]["median_pct"], grasp=grasp, place=sum(r["place"] for r in sim),
            collisions=sum(r["collision"] for r in sim), closure_errors=times, height_errors=heights,
            timing_recovered=in_time, height_recovered=low_height, both_wrist_projections_negative=wrist_negative,
            go=go, switch=switch, robust=robust))
    chosen = max(options, key=lambda r: (r["go"], r["robust"], r["grasp"], r["place"], r["common"],
                                         -r["collisions"], r["median_pct"]))
    verdict = "Go" if chosen["go"] else "分支 B" if chosen["switch"] else "未达到放行门槛"
    return dict(verdict=verdict, selected=chosen, candidates=options,
                timing_rule="至少两条首闭误差绝对值 ≤8 步，且无提前 >8 步",
                height_rule="三条相对专家指垫高度绝对误差中位数 ≤3 cm")


def plot(root, updates, scores):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    x = [r["step"] for r in updates][24:]
    for key in ("fm", "cf_slot_loss", "total"):
        y = np.convolve([r[key] for r in updates], np.ones(25)/25, "valid")
        axes[0,0].plot(x, y, label=key)
    axes[0,0].set(ylabel="Loss, 25-step mean")
    axes[0,0].legend()
    for key in ("encoder_grad", "lora_grad"):
        axes[0,1].plot(x, np.convolve([r[key] for r in updates], np.ones(25)/25, "valid"), label=key)
    axes[0,1].set(ylabel="Gradient norm before clipping")
    axes[0,1].legend()
    stage = [r for r in scores if r["seed"] == 173 and r["arm"] == "stage2"]
    steps = [r["step"] for r in stage]
    axes[1,0].plot(steps, [r["success"] for r in stage], marker="o")
    axes[1,0].set(ylabel="Val follows (of 6)", ylim=(0,6.25))
    for key in ("median_pct", "pure_pct"):
        axes[1,1].plot(steps, [r[key] for r in stage], marker="o", label=key)
    axes[1,1].set(ylabel="Val response (%)")
    axes[1,1].legend()
    for axis in axes.flat:
        axis.set(xlabel="Stage 2 optimizer updates")
        axis.grid(alpha=.2)
    fig.savefig(root / "curves.png", dpi=170)
    plt.close(fig)


def report(root):
    training = read(root / "train_done.json")
    assert training["steps"] == STEPS
    updates, telemetry = audit_training(root)
    scores, common = paired_scores(root, training["closed_steps"])
    sim = closure(root, training["closed_steps"])
    gate = decide(scores, common, sim, training["closed_steps"])
    write_json("decision.json", gate, root)
    plot(root, updates, scores)
    val = ["| 权重 | 步数 | 种子 | 跟随 | 三种子共同 | 均值 / 中位数 % | 腕图投影 | 纯噪声 % |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in scores:
        val.append(f"| {r['arm']} | {r['step']} | {r['seed']} | {r['success']}/6 | "
                   f"{common.get((r['arm'],r['step']), '—')} | {r['mean_pct']:.2f} / {r['median_pct']:.2f} | "
                   f"{r['wrist_flow']:+.3f} | {r['pure_pct']:.2f} |")
    table = ["| 权重 / 步数 | Demo | 抓起 / 放置 | 峰值 N | 抬升 / 书距后格 XY cm | 首闭 / 专家 | 指垫高度差 cm / 指宽 mm | t32 外图 / 腕图 | t32 生成闭爪步 |",
             "|---|---:|---|---:|---:|---:|---:|---:|---|"]
    fmt = lambda x, digits=2: "—" if x is None else f"{x:.{digits}f}"
    links = []
    for r in sim:
        table.append(f"| {r['arm']} {r['step']} | {r['demo']} | {int(r['grasp'])} / {int(r['place'])} | "
                     f"{r['peak_force_n']:.2f} | {r['height_cm']:.2f} / {r['book_min_xy_cm']:.2f} | "
                     f"{r['first_close'] or '—'} / {r['expert_close']} | "
                     f"{fmt(r['pad_height_error_cm'])} / {fmt(r['finger_width_mm'])} | "
                     f"{fmt(r['external_flow'],3)} / {fmt(r['wrist_flow'],3)} | {r['generated_close_steps']} |")
        if r["panel"]:
            links.append(f"- [{r['arm']} {r['step']} demo {r['demo']} t32]({r['panel']})")
    lines = ["# Stage 2 低比例专家课程续训", "",
             f"**{gate['verdict']}。** 联合选模为 Stage 2 第 {gate['selected']['step']} 步。", "",
             "复用 mlp265-1500 编码器与视频 LoRA，重置 AdamW。编码器 5e-5，LoRA 2e-5，零 warmup。"
             "每步三对 CF + 两个专家窗，FM 除以 8，高噪声差分除以 3。训练和评测仅使用锁定 Train 和 Val。", "",
             f"总计 {STEPS} 次更新。CF 槽 {telemetry['total_cf']}，其中 {telemetry['active_cf']} 次高噪声差分。"
             f"全任务专家窗 {telemetry['expert_counts']}，抓书窗 {telemetry['book_counts']}。"
             f"每卡峰值分配 {telemetry['peak_gib']:.2f} GiB。训练含定点评测 {training['seconds']/3600:.2f} 小时。", "",
             "## Val 反事实跟随", "", *val, "", "## Val 真仿真与病灶复查", "", *table, "",
             "## 关键双视角对比", "", *links, "",
             "硬停于 Val。保留本轮四个指定 checkpoint 与所有历史权重。"]
    (root / "report.md").write_text("\n".join(lines) + "\n")
    print(gate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
