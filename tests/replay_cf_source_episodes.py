"""Replay local expert candidates from LIBERO reset states to identify missing CF provenance."""

import json
import tarfile
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
from libero.libero.envs.env_wrapper import ControlEnv

from idm_book_sim import ASSETS
from trace_cf_parents import DATA, OUT, ROOT


def context_states():
    rows = list(map(json.loads, (DATA / "contexts.jsonl").read_text().splitlines()))
    groups = defaultdict(list)
    for path in sorted((DATA / "shards").glob("contexts-*.tar")):
        with tarfile.open(path, "r:") as archive:
            for member in archive:
                if member.isfile():
                    cid = int(Path(member.name).stem)
                    with np.load(archive.extractfile(member), allow_pickle=False) as obj:
                        groups[rows[cid]["parent_id"]].append((cid, obj["simulator_state"]))
    return {p:sorted(v, key=lambda x:x[1][0]) for p, v in groups.items()}


def rank_episode_targets(states, targets):
    time = np.rint(20 * targets[:, 0]).astype(int)
    scores = {}
    for ep, s in states.items():
        delta = s[np.minimum(time, len(s) - 1), 1:8] - targets[:, 1:8]
        scores[ep] = np.abs(delta - np.median(delta, axis=0)).mean() + .2*np.abs(delta).mean()
    return sorted(scores, key=scores.get)


def rank_resets(env, initials, targets):
    model = env.sim.model
    # XY positions of free objects are distinctive before grasp or contact.
    qaddr = model.jnt_qposadr[model.jnt_type == 0].astype(int) + 1
    if not len(qaddr):
        return list(range(len(initials)))
    earliest = targets[:min(5, len(targets))]
    scores = np.stack([np.min(np.linalg.norm(
        initials[:, None, j:j+2] - earliest[None, :, j:j+2], axis=2), axis=1) for j in qaddr], axis=1)
    # Give greatest weight to the object that was stationary across the early contexts.
    # These scores generate hypotheses only; they cannot certify their source.
    values = scores.min(axis=1) + .01*scores.mean(axis=1)
    return np.argsort(values).tolist()


def simulate(env, initial, actions, times, truth):
    env.seed(0)
    env.reset()
    env.robots[0].gripper.current_action = np.zeros(env.robots[0].gripper.dof)
    env.set_init_state(initial)
    predicted = []
    for t in range(max(times) + 1):
        if t in times:
            predicted.append(env.sim.get_state().flatten().copy())
        if t < max(times):
            env.step(actions[min(t, len(actions)-1)].astype("float32", copy=False))
    got = np.stack(predicted)
    assert len(got) == len(truth)
    err = np.abs(got - truth)
    return dict(joint_mae_rad=float(err[:, 1:8].mean()), joint_max_rad=float(err[:, 1:8].max()),
                per_time_joint_mae_rad=err[:, 1:8].mean(axis=1).tolist(),
                per_time_state_max=err.max(axis=1).tolist(),
                max_state_error=float(err.max()))


def main():
    tasks = json.loads((DATA / "dataset.json").read_text())["tasks"]
    provenance = json.loads((OUT / "cf_parent_provenance.json").read_text())["parents"]
    groups = context_states()
    todo = defaultdict(list)
    for key, row in provenance.items():
        if not row["episodes"] or int(key) in (57, 202, 205, 229):
            todo[row["task"]].append(int(key))
    results = {}
    for task, parents in sorted(todo.items()):
        suffix = "_" + tasks[task]["prompt"].replace(" ", "_")
        path, = (ROOT / "dataset/libero_10").glob("*" + suffix + "_demo.hdf5")
        with h5py.File(path) as file:
            states = {int(k[5:]):v["states"][:] for k,v in file["data"].items()}
            actions = {int(k[5:]):v["actions"][:].astype("float32") for k,v in file["data"].items()}
        bddl, = (ASSETS / "bddl_files/libero_10").glob("*" + suffix + ".bddl")
        init_file = ASSETS / "init_files/libero_10" / (bddl.stem + ".pruned_init")
        initials = np.asarray(torch.load(init_file, weights_only=False, map_location="cpu"))
        env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_renderer=False,
                         has_offscreen_renderer=False, control_freq=20, hard_reset=False, ignore_done=True)
        try:
            for parent in parents:
                pairs = groups[parent]
                targets = np.stack([state for _, state in pairs])
                candidates = rank_episode_targets(states, targets)
                initials_ranked = rank_resets(env, initials, targets)
                known = provenance[str(parent)]["episodes"]
                # A positive action witness and a different expert episode are controls.
                eps = list(dict.fromkeys(known + candidates[:2]))
                unique = {round(state[0]*20):state for _, state in pairs}
                ts = sorted(unique)[:3 if len(unique) < 5 else 5]
                truth = np.stack([unique[t] for t in ts])
                out = []
                for ep in eps:
                    for initial_idx in initials_ranked[:2]:
                        stats = simulate(env, initials[initial_idx], actions[ep], ts, truth)
                        out.append(dict(episode=ep, initial_state=initial_idx, **stats))
                results[parent] = dict(task=task, known=known, times=ts, candidates=out)
                best = min(out, key=lambda x:x["joint_mae_rad"])
                print("SOURCE REPLAY", parent, "action-witness", known, "best episode/init",
                      best["episode"], best["initial_state"], "joint MAE", best["joint_mae_rad"],
                      "full state max", best["max_state_error"], flush=True)
                (OUT / "cf_source_physics.json").write_text(json.dumps(results, indent=2)+"\n")
        finally:
            env.close()


if __name__ == "__main__":
    main()
