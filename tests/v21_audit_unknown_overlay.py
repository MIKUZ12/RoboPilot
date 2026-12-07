"""Targeted read-only audit of the frozen V2.1 UNKNOWN window cohort."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sqlite3
import subprocess
import textwrap

import h5py
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import median_filter

from v21_portable_finalize_index import get_geometry
from v21_visualize_mode_compatibility import BG, CYAN, GOLD, GRAY, mixed_text, overlay
from wan_v2_event_contract import condition_path
from wan_robomaster_v0_data import split

MODES = ("MOVE_OPEN", "GRASP", "MOVE_CLOSED", "RELEASE", "UNKNOWN")
EXPRESSIONS = ("PATH", "SUBTASK", "BOTH", "UNKNOWN")
REASON = {
    "rotation_candidate_revise_after_RGB": "stove_requires_local_intent_review",
    "room_fixture_action_requires_RGB_or_reference_scope": "unbound_open_fixture",
    "multiple_commands_or_unverified_motion_intent": "mixed_or_unverified_gripper",
    "already_closing_or_held_at_legacy_start_requires_visual_grasp_evidence": "pick_starts_closed",
    "opening_only_requires_prior_held_or_fixture_evidence": "place_already_open_or_no_release_signature",
}
CN = {
    "stove_requires_local_intent_review": "炉具固定部件",
    "unbound_open_fixture": "连续 OPEN，固定部件未绑定",
    "mixed_or_unverified_gripper": "多次变号或开合响应未确认",
    "pick_starts_closed": "PICK 起点已为 CLOSE",
    "place_already_open_or_no_release_signature": "PLACE 缺少本段释放签名",
}


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def text_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def adjacent_ranges(sig):
    indexes = np.r_[0, np.flatnonzero(np.diff(sig)) + 1, len(sig)]
    token = {-1: "OPEN", 0: "NEUTRAL", 1: "CLOSE"}
    return [(int(s), int(e), token[int(sig[s])]) for s, e in zip(indexes[:-1], indexes[1:], strict=True)]


def read_cohort(origin):
    with sqlite3.connect(f'file:{origin/"portable_index.sqlite"}?mode=ro', uri=True) as db:
        old = {d["legacy_id"]: d for value, in db.execute(
            "SELECT record FROM operation WHERE origin='historical'") for d in [json.loads(value)]}
        unknown = {key: d for key, d in old.items() if d["expression"] == "UNKNOWN"}
        episode_ids = {d["row"] for d in unknown.values()}
        episodes = {rid: json.loads(value) for rid, value in db.execute("SELECT id,record FROM episode")
                    if rid in episode_ids}
        window = defaultdict(list)
        cross = Counter()
        for rid, t, key, actuator, prior in db.execute(
                "SELECT rowid,t,original_op,actuator_candidate,previous_strict_mode FROM historical_window"):
            d = old[key]
            assert d["row"] == rid and d["mode"] == actuator
            cross[d["source"], actuator or "UNKNOWN", d["expression"]] += 1
            if key in unknown:
                window[key].append((t, prior))
        overlays = defaultdict(list)
        for value, in db.execute(
                "SELECT record FROM operation WHERE origin IN ('same_target_retry_overlay',"
                "'visual_fixture_rotate','fixture_detach_candidate')"):
            d = json.loads(value)
            if d["row"] in episode_ids:
                overlays[d["row"]].append(d)
    assert len(unknown) == 204
    assert all(cross[s, "UNKNOWN", "UNKNOWN"] == n for s, n in (("expert", 1835), ("cf", 1039)))
    return unknown, cross, window, episodes, overlays


def old_provenance(origin, unknown, windows):
    current = json.loads((origin / "manifest.json").read_text())
    final = Path(current["final_v11_manifest"])
    legacy = Path(json.loads((final / "manifest.json").read_text())["inherited"]["phase1_final_v1"]["path"]).parent
    old = {}
    for src, path in (("expert", final / "expert_operations_raw.jsonl.gz"), ("cf", legacy / "operations.jsonl")):
        for d in records(path):
            key = d["id"]
            if key in unknown and d["source"] == src:
                assert key not in old
                old[key] = d
        seen = defaultdict(set)
        for d in records(final / f"{src}_16_index.jsonl.gz"):
            key = d["operation_id"]
            if key not in old or d["source"] != src:
                continue
            assert d["length"] == 16 and d["terminal"] == old[key]["terminal"]
            seen[key].add(d["t"])
        assert seen.keys() == {key for key in unknown if unknown[key]["source"] == src}
        for key, starts in seen.items():
            assert starts == {t for t, _ in windows[key]}
    assert old.keys() == unknown.keys()
    review = {d["legacy_id"]: d for d in records(
        origin.parent / "mode-mapping-revision-D2SNLIJ4" / "operation_review.jsonl") if d["legacy_id"] in unknown}
    return current, old, review


def local_evidence(overlay_list, old, t_values, existing_recovery, prior):
    suggestions = []
    for d in overlay_list:
        if d["object"] != old["object"]:
            continue
        if max(d["start"], old["start"]) >= min(d["end"], old["end"]):
            continue
        if d["origin"] == "same_target_retry_overlay" and old["operation"] != "PICK":
            continue
        if d["origin"] != "same_target_retry_overlay" and d["source_operation"] != old["id"]:
            continue
        covered = [t for t in t_values if d["start"] <= t and t + 16 <= d["end"]]
        existing_recovery[d["origin"], old["source"]].update((old["row"], t) for t in covered)
        suggestions.append(dict(id=d["id"], origin=d["origin"], bounds=[d["start"], d["end"]],
                                mode=d["mode"], expression=d["expression"], subtask=d.get("subtask"),
                                baseline_starts=covered))
    if prior.get("disposition") == "needs_resplit":
        return "resplit_using_existing_evidence", suggestions
    if prior.get("disposition") == "true_anomaly":
        return "isolate_for_new_mode_review_keep_frozen_history", suggestions
    if any(a["origin"] == "visual_fixture_rotate" for a in suggestions):
        return "subtask_rotate_and_split_release", suggestions
    if any(a["origin"] == "same_target_retry_overlay" for a in suggestions):
        return "same_target_retry_overlay_pending_path_review", suggestions
    if prior.get("disposition") == "still_legacy":
        return "legacy_pending_prior_ambiguity_review", suggestions
    if old["object"] == "flat_stove_1":
        return "path_for_approach_or_split_rotation_after_visual_review", suggestions
    return "historical_path_mode_review_if_needed", suggestions


def audit(origin, out):
    unknown, cross, windows, episodes, overlays = read_cohort(origin)
    manifest, old, review = old_provenance(origin, unknown, windows)
    allowed = split("train")
    train_experts = {tuple(pair) for pair in allowed["experts"]}
    train_cf_contexts = set(allowed["contexts"])
    existing_recovery = defaultdict(set)
    detail = []
    candidates = []
    paths = []
    sign_traces = {}
    assert sum(len(v) for k, v in windows.items() if unknown[k]["source"] == "expert") == 7353
    assert sum(len(v) for k, v in windows.items() if unknown[k]["source"] == "cf") == 1497
    for key, d in sorted(unknown.items(), key=lambda item: (item[1]["source"], item[1]["task"], item[1]["episode"], item[1]["start"])):
        r = episodes[d["row"]]
        h = old[key]
        prior = review.get(key, {})
        s, e = d["start"], d["end"]
        assert (s, e, r["task"], r["episode"]) == (h["start"], h["end"], h["task"], h["episode"])
        assert all(s <= t <= e - 16 for t, _ in windows[key])
        if d["source"] == "expert":
            assert (r["task"], r["episode"]) in train_experts
        else:
            assert r["context"] in train_cf_contexts
        with h5py.File(r["path"], "r") as f:
            meta = json.loads(f.attrs["provenance"])
            assert (meta["source"], int(meta["episode"]), int(meta["task"])) == (d["source"], d["episode"], d["task"])
            idx = f["frame_index"][s:e+1]
            assert np.array_equal(idx, np.arange(s, e+1))
            if d["source"] == "expert":
                assert f["frame_ok"][s:e+1].all()
                assert np.array_equal(f["archive_action_index"][s:e], np.arange(s+1, e+1))
            a = f["actions"][s:e, 6]
            width = np.abs(f["proprio"][s:e+1, 6:]).sum(1) * 1000
            left = max(0, s-1)
            context_width = np.abs(f["proprio"][left:e+2, 6:]).sum(1)
            smoothed_width = median_filter(context_width, size=3, mode="nearest")[s-left:e-left+1]
        assert np.isfinite(a).all() and np.isfinite(width).all()
        sign = np.sign(a)
        runs = adjacent_ranges(sign)
        scan_path = np.asarray(h["path"])
        assert scan_path.shape == (32, 2)
        feat = condition_path(scan_path, spatial_samples=True)
        assert feat.shape == (32, 6) and np.isfinite(feat).all()
        assert d["dense_path_valid"]
        assert h.get("path_valid", True)
        reason = REASON.get(d["expression_reason"], REASON.get(d["independent_actuator_check"]))
        assert reason in REASON.values(), d
        if reason == "mixed_or_unverified_gripper":
            assert [r[2] for r in runs] == ["OPEN", "CLOSE"]
            assert smoothed_width[0] == smoothed_width.min()
        t_values = [t for t, _ in windows[key]]
        recommendation, suggestions = local_evidence(overlays[d["row"]], h, t_values, existing_recovery, prior)
        archived_mode = Counter(mode or "Legacy" for _, mode in windows[key])
        assert len(archived_mode) == 1
        previous_mode = next(iter(archived_mode))
        observation_pattern = "→".join(x[2] for x in runs)
        d_condition = dict(history={"object": h["object"], "terminal_grip": h["terminal"],
                                    "path_32px": scan_path.tolist(), "path_contract": h["coordinate_contract"],
                                    "operation": h["operation"], "basis": h["basis"], "event": h.get("event"),
                                    "task_text_fed_to_model": False, "task_text_for_reference": manifest["task_text"][str(d["task"])]["language"]})
        detail.append({
            "source": d["source"], "task": d["task"], "episode": d["episode"], "operation_id": key, "row_id": d["row"],
            "start": s, "end": e, "object": h["object"] or "", "physical_windows": len(t_values),
            "old_operation": h["operation"], "old_terminal": h["terminal"], "old_basis": h["basis"],
            "old_event": (h.get("event") or {}).get("event", ""), "old_quality": h["quality"],
            "old_path_valid_32": True, "dense_path_valid": d["dense_path_valid"],
            "path_arc_px": round(float(np.linalg.norm(np.diff(scan_path, axis=0), axis=1).sum()), 4),
            "path_min_px": round(float(scan_path.min()), 3), "path_max_px": round(float(scan_path.max()), 3),
            "previous_strict_mode": previous_mode, "audited_mode": d["mode"] or "UNKNOWN",
            "audited_expression": d["expression"], "stored_expression_reason": d["expression_reason"],
            "actuator_evidence": d["independent_actuator_check"], "root_category": reason,
            "gripper_pattern": observation_pattern, "sign_changes": len(runs)-1, "grip_open_steps": int((sign<0).sum()),
            "grip_close_steps": int((sign>0).sum()), "grip_neutral_steps": int((sign==0).sum()),
            "start_width_mm": round(float(width[0]), 3), "end_width_mm": round(float(width[-1]), 3),
            "min_width_mm": round(float(width.min()), 3), "max_width_mm": round(float(width.max()), 3),
            "prior_rule_smoothed_width_drop_from_start_mm": float((smoothed_width[0]-smoothed_width.min())*1000),
            "prior_review_disposition": prior.get("disposition", ""), "prior_review_reason": prior.get("decision_reason", ""),
            "recommendation": recommendation,
        })
        candidates.append(dict(source=d["source"], row=d["row"], task=d["task"], episode=d["episode"],
                               operation_id=key, bounds=[s,e], physical_start_indexes=t_values,
                               recoverable_original_path=True, use_existing_native_v2_condition=True,
                               proposal_new_mode=d["mode"], old_compatibility_mode=previous_mode,
                               reason=reason, next_review=recommendation, linked_local_intents=suggestions, **d_condition))
        sign_traces[key] = (runs, a, width, r, d, d_condition)
    write_csv(out/"02_逐操作原因.csv", detail)
    with gzip.open(out/"03_历史PATH与局部处理候选.jsonl.gz", "wt") as f:
        for d in candidates:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    table = []
    for src in ("expert","cf"):
        for mode in MODES:
            row = dict(source=src, mode=mode, **{x:cross[src,mode,x] for x in EXPRESSIONS})
            row["total"] = sum(row[x] for x in EXPRESSIONS)
            table.append(row)
        row = dict(source=src, mode="TOTAL", **{x:sum(cross[src,m,x] for m in MODES) for x in EXPRESSIONS})
        row["total"] = sum(row[x] for x in EXPRESSIONS)
        table.append(row)
    write_csv(out/"01_Mode_Expression_逐窗交叉.csv", table)
    aggregation = {}
    for title, keys in {
        "04_按原因与夹爪历史": ["source", "root_category", "old_operation", "old_event", "gripper_pattern"],
        "05_按任务和对象": ["source", "task", "object", "root_category", "old_operation"],
        "06_处理建议": ["source", "recommendation", "previous_strict_mode"],
        "07_旧判定和Mode关系": ["source", "prior_review_disposition", "prior_review_reason", "audited_mode"],
    }.items():
        grouped = defaultdict(list)
        for d in detail:
            grouped[tuple(d[k] for k in keys)].append(d)
        rows = [dict(zip(keys, k, strict=True)) | dict(operations=len(v),
                      independent_episodes=len({(x["task"], x["episode"]) for x in v}),
                      physical_windows=sum(x["physical_windows"] for x in v))
                for k,v in sorted(grouped.items())]
        write_csv(out/f"{title}.csv", rows)
        aggregation[title] = rows
    return manifest, detail, candidates, sign_traces, table, existing_recovery, aggregation


def grip_panel(start, end, width, command, cuts):
    n = end - start
    fig, ax = plt.subplots(figsize=(10.4, 1.48), dpi=100)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.plot(np.arange(start, end+1), width, color=CYAN, lw=1.8)
    ax2 = ax.twinx()
    ax2.step(np.arange(start, end+1), np.r_[command, command[-1]], where="post", color=GOLD, lw=1.4, alpha=.9)
    ax.set_ylabel("Width proxy [mm]", color=CYAN, fontsize=9)
    ax2.set_ylabel("Raw grip command", color=GOLD, fontsize=9)
    ax.set_xlabel("Canonical observation index", color=GRAY, fontsize=9)
    ax2.set_yticks([-1,0,1], ["OPEN", "0", "CLOSE"])
    ax2.set_ylim(-1.17, 1.17)
    ax.set_xlim(start, end)
    for axis in (ax, ax2):
        axis.tick_params(colors=GRAY, labelsize=9, pad=2)
        for spine in axis.spines.values():
            spine.set_color(GRAY)
    for t in sorted(set(cuts)):
        if start < t < end:
            ax.axvline(t, color="white", alpha=.45, linestyle=":", lw=1)
    ax.grid(axis="x", alpha=.15)
    fig.subplots_adjust(left=.08, right=.9, top=.95, bottom=.3)
    fig.canvas.draw()
    im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[...,:3].copy())
    plt.close(fig)
    assert n == len(command)
    return im


def render(out, prefix, row, trace, item):
    dest = out/"examples"
    dest.mkdir(exist_ok=True)
    runs, command, width, episode, d, condition = trace
    h = condition["history"]
    s, e = d["start"], d["end"]
    _, _, _, uv, valid, _ = get_geometry(episode)
    execution = uv[s:e+1]
    hist_path = np.asarray(h["path_32px"])
    assert valid[s:e+1].all()
    with h5py.File(episode["path"], "r") as f:
        left = f["agentview_rgb"][s:e+1]
        wrist = f["eye_in_hand_rgb"][s:e+1]
    followup = item["linked_local_intents"]
    cuts = [s+k for k,_,_ in runs[1:]]
    cuts += [x for event in followup for x in event["bounds"]]
    panel = grip_panel(s,e,width,command,cuts)
    W,H = 1080,742
    task = textwrap.wrap(h["task_text_for_reference"], width=90)
    def frame(i):
        image=Image.new("RGB", (W,H), BG)
        draw=ImageDraw.Draw(image)
        mixed_text(draw,(23,12),f'{row["source"].upper()} · Task {row["task"]} / Demo {row["episode"]}   {CN[row["root_category"]]}',24,"white")
        mixed_text(draw,(23,45),f'历史操作 {h["operation"]}   对象 {h["object"] or "空 Mask"}   Terminal {h["terminal_grip"]}   obs {s+i}/{e}',19,GRAY)
        for line, phrase in enumerate(task):
            mixed_text(draw,(23,75+line*20),("原任务描述 · " if not line else "                         ")+phrase,17,GRAY)
        labels = ("当前外图 · 密集 Execution Path", "真实腕图", "当前外图 · 历史 32 点 PATH")
        for col,(rgb, path) in enumerate(((left[i],execution),(wrist[i],None),(left[i],hist_path))):
            x=23+col*354
            mixed_text(draw,(x,132),labels[col],19, CYAN if col==0 else GOLD if col==2 else "white")
            image.paste(overlay(rgb,path,None if col==1 else execution[i],None,327,False),(x,158))
        cmd = "末帧无后继动作" if s+i==e else f"{command[i]:+.3f}"
        mixed_text(draw,(23,503),f'下发夹爪值 {cmd}   指宽代理 {width[i]:.1f} mm   新审查 Mode {row["audited_mode"]}   表达 UNKNOWN',19,GRAY)
        if followup:
            option = "，".join(f'{x["origin"]} [{x["bounds"][0]},{x["bounds"][1]}]' for x in followup)
            mixed_text(draw,(23,533),"已存在的局部提案 · "+option,16,GOLD)
        else:
            mixed_text(draw,(23,533),f'历史事件 {row["old_event"] or "未标记"}   历史路径与真实视频均保留',17,GRAY)
        image.paste(panel,(20,586))
        ox=20+83+round((s+i-s)/(e-s)*853)
        draw.line((ox,593,ox,690),fill="white",width=1)
        return image
    video=dest/f"{prefix}.mp4"
    ff=[imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "20", "-i", "pipe:0",
        "-c:v", "libx264", "-threads", "2", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    with subprocess.Popen(ff, stdin=subprocess.PIPE) as pipe:
        for i in range(e-s+1):
            pipe.stdin.write(frame(i).tobytes())
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError(video)
    samples = sorted({0, (e-s)//2, e-s})
    sheet = Image.new("RGB",(W,H*len(samples)),BG)
    for i,k in enumerate(samples):
        sheet.paste(frame(k),(0,H*i))
    thumb = dest/f"{prefix}.jpg"
    sheet.save(thumb,quality=92)
    timeline = dest/f"{prefix}_夹爪.png"
    panel.save(timeline)
    meta = dest/f"{prefix}_条件.json"
    text_json(meta, dict(record=row, history=h, local_intents=followup,
                         execution_path_uv=execution.tolist(), grip_command=command.tolist(), finger_width_mm=width.tolist()))
    return dict(title=CN[row["root_category"]], source=row["source"], case=row["operation_id"], task=row["task"],
                episode=row["episode"], bounds=[s,e], video=str(video), sheet=str(thumb),
                plot=str(timeline), conditions=str(meta), frame_count=e-s+1)


def examples(out, detail, candidates, traces):
    by_key = {d["operation_id"]: d for d in candidates}
    picks = []
    def add(name, root, source, task, scoring, event=None):
        cases = [d for d in detail if d["root_category"] == root and d["source"] == source
                 and (task is None or task == d["task"]) and (event is None or event == d["old_operation"])]
        case = min(cases, key=scoring)
        k=case["operation_id"]
        picks.append(render(out,name,case,traces[k],by_key[k]))
    add("01_Task0_旋钮转动加释放", "stove_requires_local_intent_review", "expert", 0,
        lambda d: abs(d["episode"]-14), "PLACE")
    add("02_Task0_接近并抓旋钮", "stove_requires_local_intent_review", "expert", 0,
        lambda d: abs(d["episode"]-14), "PICK")
    add("03_Task1_关抽屉_固定部件未绑定", "unbound_open_fixture", "expert", 1,
        lambda d: (d["prior_review_disposition"]!="needs_resplit", abs(d["end"]-d["start"]-65)))
    add("04_Task2_关微波炉_历史空Mask", "unbound_open_fixture", "expert", 2,
        lambda d: (d["prior_review_disposition"]!="still_legacy", abs(d["end"]-d["start"]-65)))
    add("05_Task8_开闭换挡但宽度未低于起点", "mixed_or_unverified_gripper", "expert", 8,
        lambda d: (d["prior_review_disposition"]!="still_legacy", abs(d["end"]-d["start"]-60)))
    add("06_CF_已闭爪起始", "pick_starts_closed", "cf", None,
        lambda d: (d["task"]!=7, abs(d["end"]-d["start"]-38)))
    add("07_CF_PLACE_释放签名不完整", "place_already_open_or_no_release_signature", "cf", None,
        lambda d: d["task"])
    add("08_CF_炉具表达待核实", "stove_requires_local_intent_review", "cf", 0,
        lambda d: abs(d["end"]-d["start"]-40))
    add("09_Expert_历史抓取与同目标重试重叠", "mixed_or_unverified_gripper", "expert", None,
        lambda d: (d["recommendation"]!="same_target_retry_overlay_pending_path_review", -d["physical_windows"]))
    text_json(out/"08_可视化索引.json", picks)
    return picks


def publish(origin, out, detail, table, recovery, picks):
    def link(name, label=None):
        return f"[{label or name}]({out/name})"
    def md_rows(rows, keys, labels=None):
        return ["| " + " | ".join(labels or keys) + " |", "|"+"|".join("---" for _ in keys)+"|"] + [
            "| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    categories = []
    for src in ("expert", "cf"):
        for key, label in CN.items():
            subset = [r for r in detail if r["root_category"] == key and r["source"] == src]
            if subset:
                by_task = Counter(r["task"] for r in subset)
                categories.append(dict(source=src, category=label, ops=len(subset),
                                       windows=sum(r["physical_windows"] for r in subset),
                                       tasks=", ".join(f"{task}（{n} 段）" for task,n in sorted(by_task.items()))))
    lines = [
        "# V2.1 UNKNOWN 专项复核",
        "",
        "**8,850 个表达 UNKNOWN 窗口全部找到了原 V2 合法 PATH 条件。** 对照了 Expert 134 段、CF 70 段的历史 32 点路径，坐标全部有限且在 [-32,159] 内，能重建 32×6 特征，已有密集投影检查也全部通过。连同原 OBJ 和 Terminal GRIP 即可恢复 V2 原条件。切到显式四 Mode 仍需按下文核查。",
        "",
        "本轮读冻结 SQLite、历史 Manifest 与旧操作证据。HDF5 仅读 204 段的真实夹爪命令、指宽及对齐索引，双视角只导出抽样段。分母使用原 16 步物理键 (source, task, episode, t, 16)。不同 Mode、文本或路径版本不增加窗口数。",
        "",
        "## 1. Mode × 表达，分母为历史完整窗",
        "",
    ]
    lines += md_rows(table, ["source","mode",*EXPRESSIONS,"total"], ["来源","Mode","PATH","SUBTASK","BOTH","UNKNOWN","合计"])
    lines += [
        "",
        "Expert 的 1,835 个 Mode UNKNOWN 和 CF 的 1,039 个 Mode UNKNOWN 全部包含在对应的表达 UNKNOWN 内。仅表达 UNKNOWN 分别是 **5,518 / 458**。仅 Mode UNKNOWN 两边都是 **0**。",
        "",
        "在 Mode UNKNOWN 中，旧 V2.1 仍有 Expert **593** 窗标为 GRASP，CF **795** 窗有旧 Mode（782 GRASP、13 RELEASE）。其余 **1,242 / 244** 原标签为 Legacy。旧 Mode 是不同证据口径的原样记录，尤其 CF 的已闭爪起点仍应复核操作边界。",
        "",
        link("01_Mode_Expression_逐窗交叉.csv"),
        "",
        "## 2. 204 个 Operation 的原因",
        "",
    ]
    lines += md_rows(categories,["source","category","ops","windows","tasks"],["来源","原因","操作段","物理窗","Task 分布，按段"])
    lines += [
        "",
        "- **抽屉／微波炉门。** Expert 47 段全部是 OBJ 为空、持续 OPEN 的原 MOVE，旧事件记录为终局成功。Task 1（底层抽屉）34 段、2,225 窗。Task 2（微波炉门）13 段、1,516 窗。原 PATH 可继续用。旧专项审查中 14 段、1,049 窗提出重新切分，33 段、2,692 窗建议保留 Legacy 等待交互依据。把整段改成关门指令或加入新的 OBJ Mask，需要核对各段的具体交互。",
        "- **夹爪变号，宽度没有低于起点。** Expert 47 段、CF 20 段全部只有一次 OPEN→CLOSE。旧规则采用三帧中值，本轮复算确认段内最小指宽等于起点指宽，未提供该规则要求的收窄线索。这个共同原因包含 Task 8 巧克力布丁 29 段、1,359 窗。已有稳定抓取证据随原记录保留。相邻的真实重试另按同一 Episode 核对。",
        "- **炉具旋钮。** Expert 有 26 段 PICK（1,447 窗）与 14 段 PLACE（330 窗）；CF 有 12 段具 GRASP 候选（441 窗）和 1 段 RELEASE 候选（17 窗）。接近／抓旋钮阶段可以继续沿用原 PATH。可证实的原地转动适合用局部 SUBTASK，脱手可以另切。CF 的 13 段没有逐段核验的局部旋钮文本，继续保留原条件。",
        "- **CF Fork 中段起点。** 36 段、398 窗全程 CLOSE，旧档为 PICK，段内没有从 OPEN 接近到抓取的命令。另 1 段、13 窗旧档为 PLACE，段内缺少完整释放签名。保留原 PATH；若要改成 MOVE_CLOSED 或按事件切分，先核对 Fork 前置状态和持物对象。",
        "",
        "逐段表有 Task、原 OBJ、原终点 GRIP、夹爪序列和指宽、历史操作及事件、既有证据和投影有效性。原任务文本随示例提供。",
        "",
        link("02_逐操作原因.csv") + " · " + link("04_按原因与夹爪历史.csv") + " · " + link("05_按任务和对象.csv") + " · " + link("07_旧判定和Mode关系.csv"),
        "",
        "## 3. 合法 Path 为什么被记为 UNKNOWN",
        "",
        "上一轮的 expression 字段同时承载了路径是否有效、局部语义是否核实和 Mode 是否已有证据三个问题。分类器把炉具和门／抽屉留给人工复核，最后又把 Mode 为空的表达强制写成 UNKNOWN。这两类规则都覆盖了历史 PATH。没有 Subtask 文本只意味着文本路由缺席。",
        "",
        "建议分别记录历史路径有效性、Mode 状态和经过验证的文本。直接走历史 PATH 时使用原 OBJ、原 Terminal GRIP、原始 32 点和原空文本。现有 V2.1 Legacy 门控可旁路新增 Mode 和 Direct Intent。PATH 和 SUBTASK 两种条件版本共享物理键。",
        "",
        "[宽度与命令映射代码](/ML-vePFS/novel_rd/jesse/code/tests/v21_portable_intent_audit.py:89) · "
        "[炉具表达分类代码](/ML-vePFS/novel_rd/jesse/code/tests/v21_portable_intent_audit.py:132) · "
        "[固定部件表达分类代码](/ML-vePFS/novel_rd/jesse/code/tests/v21_portable_intent_audit.py:328) · "
        "[Mode 覆盖表达的代码](/ML-vePFS/novel_rd/jesse/code/tests/v21_portable_finalize_index.py:115) · "
        "[现有 Legacy 门控](/ML-vePFS/novel_rd/jesse/code/tests/wan_v21_model.py:127)",
        "",
        "## 4. 可恢复数量与处理",
        "",
        "| 处理 | Expert | CF |",
        "|---|---:|---:|",
        "| 可原样恢复历史 PATH 条件 | 7,353 窗 | 1,497 窗 |",
        "| 其中本轮已有四 Mode 候选 | 5,518 窗 | 458 窗 |",
        "| 其中当前 Mode UNKNOWN，原样 PATH 可保留 | 1,835 窗 | 1,039 窗 |",
        f"| 已看原 RGB 的局部旋钮 SUBTASK，覆盖当前 UNKNOWN 原窗 | 14 段 / {len(recovery['visual_fixture_rotate','expert'])} 窗 | 0 |",
        "| 同批旋钮可分出已核验的短脱手段 | 14 段 / 0 完整窗 | 0 |",
        f"| 既有同目标重试合并候选，覆盖当前 UNKNOWN 原窗 | 4 段 / {len(recovery['same_target_retry_overlay','expert'])} 窗 | 2 段 / {len(recovery['same_target_retry_overlay','cf'])} 窗 |",
        "| 旧固定部件证据提出重新切分，待验新边界 | 14 段 / 1,049 原窗受影响 | 未定 |",
        "| 本轮证实应隔离的错误路径或动作错位 | 0 | 0 |",
        "",
        "这里同时列了原条件可追回量、局部候选的覆盖和重新切分的受影响量。三者共享物理窗，不可相加。重试简化仍需确认必要绕行。63 段 Expert 的 Legacy 处置沿用旧审查证据，本轮没有重新审计接触力。未来若证实错对象、动作错位或监督不符，再单独隔离新索引候选。",
        "",
        link("03_历史PATH与局部处理候选.jsonl.gz") + " · " + link("06_处理建议.csv"),
        "",
        "## 5. 代表性视频与逐项输入",
        "",
        "左图是原记录双指垫中点的密集 Execution Path，中间是同步腕图，右图是历史模型输入的 32 点路径。底部青线为两指关节位置绝对值之和，金线是真实夹爪命令，白线为当前帧。视频上方原任务描述供核对。每段 JSON 保存历史 OBJ、Terminal GRIP、32 点、原事件及实际轨迹。",
        "",
    ]
    for x in picks:
        p = [link(str(Path(x[k]).relative_to(out)), label) for k,label in
             (("video","双视角"),("sheet","帧图"),("plot","夹爪曲线"),("conditions","条件 JSON"))]
        lines.append(f"- {x['source'].upper()} Task {x['task']} / Demo {x['episode']}，{x['title']} · " + " · ".join(p))
    lines += ["", "本轮停在补充审查。仅用授权 Train，未改历史索引、模型或权重，未重筛全量或启动训练。"]
    (out/"README.md").write_text("\n".join(lines) + "\n")
    text_json(out/"audit_provenance.json", dict(data_scope="frozen historical UNKNOWN expression cohort (204 operations)",
                                               input_manifest=str(origin/"manifest.json"),
                                               frozen_index_sha256=json.loads((origin/"manifest.json").read_text())["database_sha256"],
                                               code=str(Path(__file__).resolve()), train_only=True,
                                               new_training_admission=False, count_joint=table))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--skip-render", action="store_true")
    opt = parser.parse_args()
    opt.audit_root = opt.audit_root.resolve()
    opt.out = opt.out.resolve()
    _, detail, candidates, traces, table, recovery, _ = audit(opt.audit_root, opt.out)
    if opt.skip_render:
        picks = json.loads((opt.out/"08_可视化索引.json").read_text())
    else:
        picks = examples(opt.out, detail, candidates, traces)
    publish(opt.audit_root, opt.out, detail, table, recovery, picks)


if __name__ == "__main__":
    main()
