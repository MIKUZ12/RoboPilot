"""Test clock-aligned action signatures against every expert, including padded tails."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import tarfile

import h5py
import numpy as np

from trace_cf_parents import DATA, OUT, ROOT


def samples_from_shards(rows, shards):
    return [r for r in rows if r["shard"] in shards]


def match_sample(x, expert, time):
    # Zero arm controls are a candidate continuation beyond the recording.
    # Padding alone carries no episode identity and cannot yield a witness.
    blocks = np.zeros((len(expert), len(x), 7), dtype=np.float64)
    for i, a in enumerate(expert):
        n = min(len(x), max(0, len(a) - time))
        blocks[i, :, 6] = a[-1, 6]
        blocks[i, :n] = a[time:time+n]
    output = []
    for order in (0, 2):
        src = np.diff(blocks[:, :, :6], n=order, axis=1)
        target = np.diff(x[:, :6], n=order, axis=0)
        # A linear additive perturbation has zero second difference. Require
        # multiple nonzero control axes and compare all six simultaneously.
        informative = (np.abs(target) > .001).sum(axis=1) >= 2
        errors = np.max(np.abs(src-target), axis=2)
        hits = (errors <= 1e-6) & informative[None]
        for j in np.flatnonzero(hits.any(axis=1)):
            positions = np.flatnonzero(hits[j] & (hits.sum(axis=0) == 1))
            if not len(positions):
                continue
            k = int(positions[0])
            output.append(dict(episode=int(j), order=order, count_unique=len(positions),
                               first_row=k, max_difference=float(errors[j,k]),
                               next_episode_min_difference=float(np.min(np.delete(errors[:,k], j)))))
    matching_claw = np.all(np.isclose(x[None, :, 6], blocks[:, :, 6], rtol=0, atol=1e-6), axis=1)
    return output, np.flatnonzero(matching_claw).tolist(), np.flatnonzero(np.diff(x[:,6])!=0).tolist()


def main():
    contexts = [json.loads(x) for x in (DATA/"contexts.jsonl").read_text().splitlines()]
    metadata = json.loads((DATA/"dataset.json").read_text())
    local = json.loads((DATA/"local_subset_4096.json").read_text())["sample_shards"]
    samples = samples_from_shards((json.loads(x) for x in (DATA/"samples.jsonl").read_text().splitlines()), local)
    base = json.loads((OUT/"cf_parent_provenance.json").read_text())["parents"]
    all_witnesses = defaultdict(list)
    claw_controls = Counter()
    negative_controls = []
    times = {}
    for path in sorted((DATA/"shards").glob("contexts*.tar")):
        with tarfile.open(path, "r:") as archive:
            for m in archive:
                if m.isfile():
                    with np.load(archive.extractfile(m), allow_pickle=False) as obj:
                        times[int(m.name.split("/")[-1].split(".")[0])] = round(obj["simulator_state"][0]*20)
    with ExitStack() as stack:
        archives = {s:stack.enter_context(tarfile.open(DATA/s, "r:")) for s in local}
        for task in metadata["tasks"]:
            suffix = task["prompt"].replace(" ", "_") + "_demo.hdf5"
            f, = (ROOT/"dataset/libero_10").glob("*_"+suffix)
            with h5py.File(f) as h:
                expert = [h["data"][f"demo_{i}"]["actions"][:].astype("float32")
                          for i in range(len(h["data"]))]
            for r in samples:
                if r["task_id"] != task["task_id"]:
                    continue
                cid = r["context_id"]
                parent = contexts[cid]["parent_id"]
                known = base[str(parent)]["episodes"]
                kind = r["perturbation"]
                # Run the nonlinear perturbation controls on independently identified parents.
                if known and kind not in ("random_arm_and_gripper", "independent_action_noise", "smooth_action_noise"):
                    continue
                with np.load(archives[r["shard"]].extractfile(r["path"]), allow_pickle=False) as obj:
                    x = obj["future_actions"].astype("float64")
                hits, claws, switches = match_sample(x, expert, times[cid])
                if known:
                    if hits:
                        errors = [w for w in hits if w["episode"] != known[0]]
                        (claw_controls.update(["incorrect_arm_signature"]) if errors
                         else claw_controls.update(["correct_arm_signature"]))
                        if errors:
                            negative_controls.append(dict(sample=r["sample_id"], parent=parent, hits=errors))
                    if kind == "independent_action_noise":
                        claw_controls.update(["noise_samples", "claw_agrees" if known[0] in claws else "claw_disagrees"])
                        if len(claws) == 1:
                            claw_controls.update(["claw_unique_correct" if claws == known else "claw_unique_incorrect"])
                else:
                    all_witnesses[parent].append(dict(sample=r["sample_id"],kind=kind,context=cid,time=times[cid],
                                                      arm=hits,gripper_compatible=claws,gripper_switches=switches))
    payload = dict(parents=all_witnesses, controls=claw_controls, incorrect_control_witnesses=negative_controls)
    (OUT/"cf_source_signatures.json").write_text(json.dumps(payload, indent=2)+"\n")
    for p, rs in sorted(all_witnesses.items()):
        print(p, [(r["sample"], [(h["episode"],h["order"],h["count_unique"]) for h in r["arm"]],
                   r["gripper_compatible"] if len(r["gripper_compatible"]) == 1 else None) for r in rs])
    print(dict(claw_controls))


if __name__ == "__main__":
    main()
