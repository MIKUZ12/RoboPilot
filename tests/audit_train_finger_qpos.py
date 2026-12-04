"""Count actual v2 supervision conditional on current finger positions, using Train only."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/OpenWAM/scripts"))
from finetune_asymmetric_libero_idm import HORIZON, LiberoWindows, write_result
from finetune_asymmetric_libero_idm_v2 import SOURCES, window_phases
from prepare_asymmetric_cf_ablation import context_clocks

BASE = ROOT / "experiments/idm-asymmetric-r1"
OUT = BASE / "val_causal_v2/train"


def statistics(weight, low, nclose, first):
    total = int(weight.sum())
    w = weight * low
    n = int(w.sum())
    counts = dict(first_open=int(w[~first].sum()), first_closed=int(w[first].sum()),
                  pure_open=int(w[nclose == 0].sum()), mixed=int(w[(nclose > 0) & (nclose < HORIZON)].sum()),
                  pure_closed=int(w[nclose == HORIZON].sum()))
    assert counts["first_open"] + counts["first_closed"] == n == sum(counts[k] for k in ("pure_open", "mixed", "pure_closed"))
    return dict(windows=total, condition_n=n, condition_fraction=n/total if total else None,
                counts=counts, fraction_given_condition={k: v/n if n else None for k,v in counts.items()},
                joint_fraction_of_all={k: v/total if total else None for k,v in counts.items()})


def main():
    run = BASE / "ft_v2"
    history = json.loads((run / "history.json").read_text())
    schedule = json.loads((run / "schedule.json").read_text())
    assert history["status"] == "complete" and history["best_step"] == 1100
    assert len(schedule["updates"]) == history["updates"][-1]["step"] == 1500
    split = json.loads((BASE / "split.json").read_text())
    train = split["splits"]["train"]
    data = LiberoWindows(ROOT / "dataset", BASE / "split.json")
    plan = defaultdict(list)
    pool_counts = Counter()
    parts = defaultdict(list)
    try:
        clocks = context_clocks(data, split)
        for step, batch in enumerate(schedule["updates"], 1):
            for w in batch:
                plan[w["source"], w["task"], w["episode"]].append((step, w["start"], w["stratum"]))
        keys = [(SOURCES[1], task, ep) for task,ep in train["experts"]]
        keys += [(SOURCES[0], data.samples[ep]["task_id"], ep) for ep in sorted(train["samples"])]
        assert set(plan) <= set(keys) and len(keys) == len(set(keys))
        for source,task,ep in keys:
            if source == SOURCES[1]:
                with h5py.File(data.paths[task], "r") as f:
                    group = f[f"data/demo_{ep}"]
                    finger = group["obs/gripper_states"][:]
                    action = group["actions"][1:,6]
                clock = 0
            else:
                with data.sample_member(ep) as member, np.load(member, allow_pickle=False) as z:
                    finger = z["observation.state"][:,6:8]
                    action = z["future_actions"][:,6]
                _, clock = clocks[data.samples[ep]["context_id"]]
            assert finger.shape == (len(action)+1, 2) and np.isfinite(finger).all()
            assert np.isfinite(action).all() and not np.any(action == 0)
            closed = action > 0
            phases = window_phases(closed)
            starts = np.arange(len(phases))
            first_close = np.flatnonzero(closed)
            eligible = (phases != "open") | (starts + HORIZON <= (first_close[0] if len(first_close) else -1))
            for phase in ("open", "closed", "closing", "release"):
                pool_counts[f"{source}/{phase}"] += int(((phases == phase) & eligible).sum())
            weights = {k:np.zeros(len(starts),np.int64) for k in ("exposed1100","exposed1500")}
            for step,index,stratum in plan[source,task,ep]:
                assert eligible[index] and phases[index] == stratum
                weights["exposed1500"][index] += 1
                weights["exposed1100"][index] += int(step <= history["best_step"])
            features = dict(finger_mm=np.abs(finger[:len(starts)].astype(np.float32).astype(np.float64))*1000,
                            task=np.full(len(starts),task), expert=np.full(len(starts),source==SOURCES[1]),
                            physical_start=starts + clock,
                            nclose=np.lib.stride_tricks.sliding_window_view(closed,HORIZON).sum(1),
                            first=closed[:len(starts)], eligible=eligible, **weights)
            for k, a in features.items():
                parts[k].append(a)
    finally:
        data.close()
    assert all(pool_counts[k] == v["starts"] for k,v in schedule["coverage"].items())
    a = {k: np.concatenate(arr) for k,arr in parts.items()}
    peak = a["finger_mm"].max(1)
    mean = a["finger_mm"].mean(1)
    early = a["physical_start"] <= 2
    counts = {}
    for scope, w in dict(actual_selected_1100=a["exposed1100"],unique_selected_1100=a["exposed1100"]>0,
                         actual_all_1500=a["exposed1500"],unique_all_1500=a["exposed1500"]>0,
                         all_v2_eligible_uniform=a["eligible"]).items():
        counts[scope] = {}
        for group,g in dict(all=np.ones(len(w), bool), expert=a["expert"], cf=~a["expert"],
                            book=a["task"]==9, book_expert=(a["task"]==9)&a["expert"],
                            book_cf=(a["task"]==9)&~a["expert"]).items():
            wg = w * g
            conditions = dict(both_fingers_below_38p5=peak < 38.5, either_finger_at_least_38p5=peak >= 38.5,
                              mean_abs_below_38p5=mean < 38.5)
            report = {k: statistics(wg, mask, a["nclose"], a["first"]) for k,mask in conditions.items()}
            report["parent_t0_to_2_both_fingers_below_38p5"] = statistics(wg*early, peak<38.5, a["nclose"], a["first"])
            report["parent_t0_both_fingers_below_38p5"] = statistics(wg*(a["physical_start"] == 0), peak<38.5, a["nclose"], a["first"])
            # Resolution matches the conditional sweep but bins real (possibly asymmetric) fingers by average magnitude.
            bounds = [36.1 + .2*i for i in range(18)]
            report["mean_abs_bands_mm"] = {f"{lo:.1f}_to_{hi:.1f}":
                statistics(wg,(mean>=lo)&(mean<hi),a["nclose"],a["first"]) for lo,hi in zip(bounds,bounds[1:])}
            counts[scope][group] = report
    assert counts["actual_all_1500"]["all"]["both_fingers_below_38p5"]["windows"] == 15000
    assert counts["actual_selected_1100"]["all"]["both_fingers_below_38p5"]["windows"] == 11000
    output = dict(threshold_mm=38.5, source_steps=dict(selected=1100,complete=1500),
        notes=["Train split membership checked for every scheduled draw and every CF parent context.",
               "One row per 16-step window indexed by source,task,episode,local start. Actual counts repeat draws; unique counts deduplicate within cohort.",
               "Both fingers below = max(abs(left),abs(right)) strictly below 38.5 mm at current observation. Separate mean-absolute and complementary controls.",
               "Expert gripper_states[t] and actions[t+1:t+17,6]; CF observation.state[t,6:8] and future_actions[t:t+16,6]. Positive=closed, negative=open; no zero in audited actions.",
               "Natural panel enumerates the legal v2 phase pools at unit weight per window (pure open only before the first local close); phase totals checked against saved sampler coverage.",
               "Physical_start is expert obs index or CF local start+round(20*context simulator time).",
               "Per-condition proportions divide by condition_n; joint_fraction_of_all divides by all windows in scope and group."],
        training_episodes=dict(expert=len(train["experts"]),cf=len(train["samples"])),counts=counts)
    OUT.mkdir(parents=True, exist_ok=True)
    write_result(OUT / "finger_qpos_counts.json",output)
    for scope in counts:
        print(scope, [(g,counts[scope][g]["both_fingers_below_38p5"]["condition_n"],
                       counts[scope][g]["both_fingers_below_38p5"]["counts"]) for g in ("all","expert","cf")],flush=True)


if __name__ == "__main__":
    main()
