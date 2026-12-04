"""Link released CF parent IDs to raw expert episodes using distinctive action sequences."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import tarfile

import h5py
import numpy as np

from idm_book_data import ROOT


DATA = ROOT / "dataset/LIBERO-CF64k"
OUT = ROOT / "experiments/idm-asymmetric-r1"
WIDTH = 16
ARM = (0, 1, 2, 3, 4, 5)
Z_ROTATION = (2, 3, 4, 5)
ROTATION = (3, 4, 5)


def key(block):
    # The two publications use float64/float32. Retrieve candidates on this grid,
    # then check all original floats and require a single matching episode.
    return np.rint(block * 100000).astype("<i4").tobytes()


def distinctive(block):
    return np.count_nonzero(np.any(np.diff(block, axis=0) != 0, axis=1)) >= 4


def expert_index(path):
    tables = {axes: defaultdict(list) for axes in (ARM, Z_ROTATION, ROTATION)}
    with h5py.File(path, "r") as source:
        expert = {int(k.split("_")[-1]):v["actions"][:, :6].astype("float32")
                  for k, v in source["data"].items()}
    for ep, actions in expert.items():
        for axes, table in tables.items():
            controls = np.ascontiguousarray(actions[:, axes])
            for i in range(len(controls) - WIDTH + 1):
                window = controls[i:i+WIDTH]
                if distinctive(window):
                    table[key(window)].append((ep, i))
    return expert, tables


def candidate_views(action, kind):
    yield ARM, action, "unchanged arm"
    if kind == "reverse_translation":
        restored = action.copy()
        restored[:, :3] *= -1
        yield ARM, restored, "undo reverse translation"
    if kind == "rotate_translation_xy":
        yield Z_ROTATION, action[:, Z_ROTATION], "unchanged Z and rotation"
    if kind.startswith("translation_") or kind == "reverse_translation":
        yield ROTATION, action[:, ROTATION], "unchanged rotation"
    if kind.startswith("scale_arm_"):
        # Test the published collection script's arm scale factors on unclipped runs.
        for scale in ((0.25, 0.5) if kind.endswith("slow") else (1.5, 2.0)):
            yield ARM, action / np.float32(scale), f"undo arm scale {scale}"


def witnesses(actions, row, expert, tables):
    links = {}
    for axes, restored, transform in candidate_views(actions, row["perturbation"]):
        for start in range(0, len(restored)-WIDTH+1, WIDTH//2):
            frame = restored[start:start+WIDTH]
            hits = tables[axes].get(key(frame), ())
            if not hits:
                continue
            confirmed = [(ep, j) for ep, j in hits if
                         np.max(np.abs(expert[ep][j:j+WIDTH][:, axes] - frame)) <= 1e-6]
            if len({ep for ep, _ in confirmed}) == 1:
                ep, j = confirmed[0]
                if ep not in links:
                    links[ep] = dict(sample=row["sample_id"], context=row["context_id"], expert_episode=ep,
                                     cf_row=start, expert_row=j, axes=axes, transform=transform)
    return links


def main():
    selected = set(json.loads((DATA / "local_subset_4096.json").read_text())["sample_shards"])
    contexts = list(map(json.loads, (DATA / "contexts.jsonl").read_text().splitlines()))
    tasks = json.loads((DATA / "dataset.json").read_text())["tasks"]
    by_task = defaultdict(list)
    for r in map(json.loads, (DATA / "samples.jsonl").read_text().splitlines()):
        if r["shard"] in selected:
            by_task[r["task_id"]].append(r)
    groups = defaultdict(list)
    with ExitStack() as stack:
        archives = {s: stack.enter_context(tarfile.open(DATA/s, "r:")) for s in sorted(selected)}
        for t in tasks:
            task = t["task_id"]
            suffix = "_" + t["prompt"].replace(" ", "_") + "_demo.hdf5"
            hdf5, = (ROOT / "dataset/libero_10").glob("*" + suffix)
            expert, tables = expert_index(hdf5)
            for row in by_task[task]:
                with archives[row["shard"]].extractfile(row["path"]) as member:
                    with np.load(member, allow_pickle=False) as sample:
                        actions = sample["future_actions"][:, :6]
                for ep, hit in witnesses(actions, row, expert, tables).items():
                    parent = contexts[row["context_id"]]["parent_id"]
                    groups[parent].append(hit)
            print("Completed action provenance for task", task, flush=True)
    all_parents = {r["parent_id"]:r["task_id"] for r in contexts}
    records = {}
    for parent, task in sorted(all_parents.items()):
        hits = groups[parent]
        candidates = Counter(h["expert_episode"] for h in hits)
        records[parent] = dict(task=task, distinct_source_episodes=len(candidates),
                               episodes=sorted(candidates), witness_count=len(hits),
                               witnesses=hits)
    counts = Counter(r["distinct_source_episodes"] for r in records.values())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cf_parent_provenance.json").write_text(json.dumps(
        dict(window_controls=WIDTH, max_control_difference=1e-6,
             matching_episode_count_histogram=counts, parents=records), indent=2) + "\n")
    print("Number of unique source episodes supported per parent:", counts)


if __name__ == "__main__":
    main()
