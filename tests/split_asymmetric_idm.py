"""Build one episode/family-disjoint manifest for the asymmetric IDM experiment."""

from collections import Counter, defaultdict
import json

import h5py
import numpy as np

from replay_cf_source_episodes import context_states
from trace_cf_parents import DATA, OUT, ROOT


def read(name):
    return json.loads((OUT/name).read_text())


def identify_sources():
    known = read("cf_parent_provenance.json")["parents"]
    extra = read("cf_source_signatures.json")
    physics = read("cf_source_physics.json")
    assert not extra["incorrect_control_witnesses"]
    assert extra["controls"]["claw_agrees"] == extra["controls"]["noise_samples"]
    sources = {}
    for key, row in known.items():
        candidates = set(row["episodes"])
        for witness in extra["parents"].get(key, ()):
            for arm in witness["arm"]:
                candidates.add(arm["episode"])
            if witness["kind"] == "independent_action_noise" and len(witness["gripper_compatible"]) == 1:
                assert len(witness["gripper_switches"]) >= 2
                candidates.update(witness["gripper_compatible"])
        if not candidates:
            # Exact multi-time physical reproduction, independent of gripper-only controls.
            for w in physics[key]["candidates"]:
                if sum(e < 1e-12 for e in w["per_time_joint_mae_rad"]) >= 2:
                    candidates.add(w["episode"])
        assert len(candidates) == 1, (key, candidates)
        sources[int(key)] = (row["task"], candidates.pop())
    return sources


def main():
    seed = 20261130
    sources = identify_sources()
    resets = read("cf_reset_families.json")
    ctx = [json.loads(x) for x in (DATA/"contexts.jsonl").read_text().splitlines()]
    samples = [json.loads(x) for x in (DATA/"samples.jsonl").read_text().splitlines()]
    local = json.loads((DATA/"local_subset_4096.json").read_text())["sample_shards"]
    tasks = json.loads((DATA/"dataset.json").read_text())["tasks"]
    representative = {}

    def root(a):
        while representative[a] != a:
            a = representative[a]
        return a

    first = {}
    def link(a, kind, value):
        first_ep = first.setdefault((a[0],kind,value), a)
        ra, rb = root(a), root(first_ep)
        representative[max(ra,rb)] = min(ra,rb)

    for t in tasks:
        path, = (ROOT/"dataset/libero_10").glob("*_"+t["prompt"].replace(" ","_")+"_demo.hdf5")
        with h5py.File(path) as file:
            for name, group in file["data"].items():
                a = (t["task_id"],int(name.split("_")[-1]))
                representative[a] = a
                link(a,"raw_start",group.attrs["init_state"][1:].tobytes())
    states = context_states()
    for p, a in sources.items():
        bank = resets[str(p)]["possible_resets"]
        assert bank, ("no reset family",p)
        for idx in bank:
            link(a,"benchmark_reset",int(idx))
        for _,state in states[p]:
            link(a,"cf_boundary",state[1:].tobytes())
    families = defaultdict(list)
    for a in sorted(representative):
        families[root(a)].append(a)
    holdout = {(9,i) for i in range(4)}
    test = {root(a) for a in holdout}
    val = set()
    rng = np.random.default_rng(seed)
    source_keys = set(sources.values())
    for t in tasks:
        groups = sorted(g for g,eps in families.items() if g[0] == t["task_id"] and g not in test
                        and any(ep in source_keys for ep in eps))
        rng.shuffle(groups)
        nval = 0
        for g in groups:
            val.add(g)
            nval += len(families[g])
            if nval >= 5:
                break
        assert nval >= 5
    which = {a:"test" if root(a) in test else "val" if root(a) in val else "train" for a in representative}
    parents = {p:dict(task=a[0],demo=a[1],split=which[a],family=list(root(a)),
                      benchmark_resets=sorted(map(int,resets[str(p)]["possible_resets"]))) for p,a in sources.items()}
    splits = {s:dict(experts=[],parents=[],contexts=[],samples=[]) for s in ("train","val","test")}
    for a in sorted(representative):
        splits[which[a]]["experts"].append(list(a))
    for p,r in parents.items():
        splits[r["split"]]["parents"].append(p)
    for c in ctx:
        splits[parents[c["parent_id"]]["split"]]["contexts"].append(c["context_id"])
    for r in samples:
        if r["shard"] in local:
            c=ctx[r["context_id"]]
            assert c["context_id"] == r["context_id"] and c["task_id"] == r["task_id"]
            splits[parents[c["parent_id"]]["split"]]["samples"].append(r["sample_id"])
    for field,total in (("experts",500),("parents",371),("contexts",10000),("samples",4096)):
        union = [tuple(v) if isinstance(v,list) else v for s in splits.values() for v in s[field]]
        assert len(union) == len(set(union)) == total
    assert all(which[a] == "test" for a in holdout)
    for eps in families.values():
        assert len({which[e] for e in eps}) == 1
    payload = dict(seed=seed, test_rollout_experts=sorted(holdout),
                   action_offsets=dict(cf=0,expert=1), parents=parents, splits=splits)
    (OUT/"split.json").write_text(json.dumps(payload, separators=(",",":"))+"\n")
    for name, split in splits.items():
        print(name,{k:len(v) for k,v in split.items()},"book demos",[e for t,e in split["experts"] if t==9])
    print("Test parents",splits["test"]["parents"], "validation tasks",Counter(t for t,e in splits["val"]["experts"]))


if __name__ == "__main__":
    main()
