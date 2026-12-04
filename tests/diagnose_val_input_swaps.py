"""Paired input interventions on five fixed validation demonstrations with common noise."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from diagnose_book_start_panel import AsymmetricIDM, LiberoWindows, ROOT, OUT, read


OUTPUT = OUT / "val_causal_v2/swap"
BOOK = ((9, 14), (9, 22), (9, 43))
CROSS = ((5, 11), (7, 14))
CHANNELS = ("fingers", "arm", "current_visual", "future_external")
CAMERAS = ("agentview_rgb", "eye_in_hand_rgb")
SEED = 173


def save(path, result):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def measure(policy, latents, state, labels):
    grip = policy.infer(latents, state, seed=SEED, chunk=0)[:, 6]
    assert len(labels) == len(grip) == 16 and (labels < 0).all()
    wrong = grip > 0
    return dict(first_wrong=bool(wrong[0]), wrong_steps=int(wrong.sum()),
                first_value=float(grip[0]), commands=grip.tolist())


def vision_intervention(policy, base, donor, channel):
    # Intervene before the VAE so temporal convolutions receive the actual hybrid RGB sequence.
    # Each condition starts a fresh Wan cache via encode(reset_cache=True).
    frames = {key: value.copy() for key, value in base.views.items()}
    if channel == "current_visual":
        for key in CAMERAS:
            frames[key][0] = donor.views[key][0]
            assert np.array_equal(frames[key][1:], base.views[key][1:])
    else:
        assert channel == "future_external"
        frames[CAMERAS[0]][1:] = donor.views[CAMERAS[0]][1:]
        assert np.array_equal(frames[CAMERAS[0]][0], base.views[CAMERAS[0]][0])
        assert np.array_equal(frames[CAMERAS[1]], base.views[CAMERAS[1]])
    return policy.encode(frames)


def run(shard):
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    samples = (BOOK[0], BOOK[2]) if shard == 0 else (BOOK[1], *CROSS)
    split = read(OUT / "split.json")["splits"]
    allowed = set(map(tuple, split["val"]["experts"]))
    assert set(samples) <= allowed
    data = LiberoWindows(ROOT / "dataset", OUT / "split.json")
    policy = AsymmetricIDM(ROOT / "ckpt/OpenWAM-IDM-Mixed-CF64k")
    policy.pipeline.eval().requires_grad_(False)
    sources, baselines = {}, {}
    try:
        for task, ep in samples:
            times = (0, 2, 3) if task == 9 else (0, 3)
            windows = {t: data.expert(task, ep, t) for t in times}
            encoded = {t: policy.encode(w.views) for t, w in windows.items()}
            sources[task, ep] = windows, encoded
            if task == 9:
                w = windows[0]
                baselines[ep] = measure(policy, encoded[0], w.state, w.actions[:, 6])
        assert policy.load_expert(OUT / "ft_v2/action_expert_step_1100.pt") == 1100
        policy.pipeline.eval().requires_grad_(False)
        for task, ep in samples:
            windows, encoded = sources[task, ep]
            pairs = [(0, 3), (2, 3)] if task == 9 else [(0, 3)]
            base = {t: measure(policy, encoded[t], w.state, w.actions[:, 6]) for t, w in windows.items()}
            if task == 9:
                prior = read(OUT / f"ft_v4/cliff/demo_{ep}.json")["rows"]
                assert all(base[t]["wrong_steps"] == prior[t]["wrong"] for t in base)
            report = dict(task=task, episode=ep, split="val", seed=SEED, chunk=0, v2_step=1100,
                          frozen_b2_t0=baselines.get(ep) if task == 9 else None, v2=base,
                          states={t: w.state.tolist() for t, w in windows.items()},
                          labels={t: w.actions[:, 6].tolist() for t, w in windows.items()}, interventions=[], sweep=[])
            path = OUTPUT / f"task_{task}_demo_{ep}.json"
            save(path, report)
            for left, right in pairs:
                for t, other in ((left, right), (right, left)):
                    w, d = windows[t], windows[other]
                    for channel in CHANNELS:
                        q, z = w.state.copy(), encoded[t]
                        latent_change = None
                        if channel in ("arm", "fingers"):
                            part = slice(6) if channel == "arm" else slice(6, 8)
                            q[part] = d.state[part]
                        else:
                            z = vision_intervention(policy, w, d, channel)
                            delta = (z - encoded[t]).abs()
                            latent_change = [float(delta[:, :, :1].max()), float(delta[:, :, 1:].max())]
                            if channel == "future_external":
                                assert latent_change[0] == 0.0, "Future RGB leaked into observed Wan latent"
                        result = measure(policy, z, q, w.actions[:, 6])
                        result.update(base=t, donor=other, channel=channel, delta_wrong=result["wrong_steps"]-base[t]["wrong_steps"],
                                      delta_first=int(result["first_wrong"])-int(base[t]["first_wrong"]),
                                      current_future_latent_max_diff=latent_change)
                        report["interventions"].append(result)
                    save(path, report)
            finger_flip = any(row["channel"] == "fingers" and (row["delta_first"] or row["wrong_steps"] == 0 and base[row["base"]]["wrong_steps"] > 0)
                              for row in report["interventions"])
            if task == 9 and finger_flip:
                w = windows[0]
                for tenth_mm in range(370, 395, 2):
                    q = w.state.copy()
                    q[6:] = [tenth_mm / 10000, -tenth_mm / 10000]
                    result = measure(policy, encoded[0], q, w.actions[:, 6])
                    result["qpos_abs_mm"] = tenth_mm / 10
                    report["sweep"].append(result)
            report["complete"] = True
            save(path, report)
            print("COMPLETE", task, ep, [(r["base"], r["donor"], r["channel"], r["wrong_steps"]) for r in report["interventions"]],
                  [(r["qpos_abs_mm"], r["wrong_steps"]) for r in report["sweep"]], flush=True)
    finally:
        data.close()


def summarize():
    cases = {case: read(OUTPUT / f"task_{case[0]}_demo_{case[1]}.json") for case in (*BOOK, *CROSS)}
    assert all(d["complete"] for d in cases.values())
    data = {}
    for (task, ep), d in cases.items():
        swaps = {}
        pairs = ((0, 3), (3, 0), (2, 3), (3, 2)) if task == 9 else ((0, 3), (3, 0))
        for recipient, donor in pairs:
            rs = [r for r in d["interventions"] if (r["base"], r["donor"]) == (recipient, donor)]
            assert {r["channel"] for r in rs} == set(CHANNELS) and len(rs) == 4
            before = d["v2"][str(recipient)]
            vals = {"baseline": [int(before["first_wrong"]), before["wrong_steps"]]}
            vals.update({r["channel"]: [int(r["first_wrong"]), r["wrong_steps"]] for r in rs})
            swaps[f"{recipient}<-{donor}"] = vals
        first_flips, block_flips = [], []
        for a, b in zip(d["sweep"], d["sweep"][1:]):
            if a["first_wrong"] != b["first_wrong"]:
                first_flips.append([a["qpos_abs_mm"], b["qpos_abs_mm"]])
            if (a["wrong_steps"] == 0) != (b["wrong_steps"] == 0):
                block_flips.append([a["qpos_abs_mm"], b["qpos_abs_mm"]])
        data[f"{task}/{ep}"] = dict(
            finger_mm={t: [v * 1000 for v in q[-2:]] for t, q in d["states"].items()},
            frozen_b2_t0=None if not d["frozen_b2_t0"] else
                [int(d["frozen_b2_t0"]["first_wrong"]), d["frozen_b2_t0"]["wrong_steps"]],
            swaps=swaps, sweep=[(r["qpos_abs_mm"], int(r["first_wrong"]), r["wrong_steps"]) for r in d["sweep"]],
            first_step_transition_brackets_mm=first_flips, all_open_transition_brackets_mm=block_flips)
    aggregates = {}
    for name, group in (("book", BOOK), ("cross_task", CROSS)):
        rows = [data[f"{task}/{ep}"] for task, ep in group]
        by_direction = {}
        for direction in rows[0]["swaps"]:
            by_direction[direction] = {
                channel: np.sum([r["swaps"][direction][channel] for r in rows], axis=0).tolist()
                for channel in ("baseline", *CHANNELS)}
        raw_max_change = {
            channel: max(abs(v - original)
                         for key in group for r in cases[key]["interventions"] if r["channel"] == channel
                         for v, original in zip(r["commands"], cases[key]["v2"][str(r["base"])]["commands"]))
            for channel in CHANNELS}
        aggregates[name] = dict(n_episodes=len(group), total_steps_each_direction=16 * len(group),
                                swaps=by_direction, max_abs_gripper_command_change=raw_max_change)
    aggregates["book"]["frozen_b2_t0"] = np.sum([data[f"9/{ep}"]["frozen_b2_t0"] for _, ep in BOOK], axis=0).tolist()
    save(OUTPUT / "summary.json", {"fields": ["first_step_false_close", "false_close_steps_of_16"],
                                   "seed": SEED, "direction": "recipient<-donor", "cases": data,
                                   "aggregates": aggregates})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("0", "1", "summary"))
    mode = parser.parse_args().mode
    if mode == "summary":
        summarize()
    else:
        with torch.inference_mode():
            run(int(mode))
