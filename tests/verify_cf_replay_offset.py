"""Replay released CF branches at both action offsets before constructing training windows."""

import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from libero.libero.envs import OffScreenRenderEnv

from idm_book_data import ROOT
from idm_book_sim import ASSETS, state8


DATA = ROOT / "dataset/LIBERO-CF64k"
OUT = ROOT / "experiments/idm-asymmetric-r1"
# The held-out book task is never used to determine this convention.
TASK_IDS = (0, 4, 8)
KINDS = ("gripper_close_delayed_4", "gripper_close_delayed_12", "random_arm_and_gripper")
STEPS = 32


def load_fields(record, fields):
    with tarfile.open(DATA / record["shard"], "r:") as archive:
        with archive.extractfile(record["path"]) as member:
            with np.load(io.BytesIO(member.read()), allow_pickle=False) as arrays:
                return [arrays[key] for key in fields]


def select_cases():
    selected = set(json.loads((DATA / "local_subset_4096.json").read_text())["sample_shards"])
    cases, used = {}, set()
    with (DATA / "samples.jsonl").open() as records:
        for line in records:
            row = json.loads(line)
            key = row["task_id"], row["perturbation"]
            if (row["shard"] in selected and key[0] in TASK_IDS and key[1] in KINDS
                    and key not in cases and row["context_id"] not in used):
                cases[key] = row
                used.add(row["context_id"])
    assert len(cases) == len(TASK_IDS) * len(KINDS)
    return cases


def replay(env, physics, actions, truth, offset):
    env.seed(173)
    env.reset()
    # MuJoCo's flattened state omits this Python-side actuator target.
    # The two branches start with identical controller state.
    gripper = env.robots[0].gripper
    gripper.current_action = np.zeros(gripper.dof)
    obs = env.set_init_state(physics.copy())
    states = [state8(obs)]
    for cmd in actions[offset:offset + STEPS]:
        obs, _, _, _ = env.step(cmd.copy())
        states.append(state8(obs))
    got = np.stack(states)
    diff = got - truth[:STEPS + 1]
    step_diff = np.diff(got, axis=0) - np.diff(truth[:STEPS + 1], axis=0)
    return dict(
        initial_xyz_error_mm=float(1000 * np.linalg.norm(diff[0, :3])),
        initial_fingers_max_mm=float(1000 * np.abs(diff[0, -2:]).max()),
        xyz_mae_mm=float(1000 * np.abs(diff[1:, :3]).mean()),
        fingers_mae_mm=float(1000 * np.abs(diff[1:, -2:]).mean()),
        xyz_increment_mae_mm=float(1000 * np.abs(step_diff[:, :3]).mean()),
        fingers_increment_mae_mm=float(1000 * np.abs(step_diff[:, -2:]).mean()),
        states=got.tolist(),
    )


def main():
    cases = select_cases()
    contexts = list(map(json.loads, (DATA / "contexts.jsonl").read_text().splitlines()))
    tasks = json.loads((DATA / "dataset.json").read_text())["tasks"]
    rows = []
    for task in TASK_IDS:
        suffix = "_" + tasks[task]["prompt"].replace(" ", "_") + ".bddl"
        bddl, = (ASSETS / "bddl_files/libero_10").glob("*" + suffix)
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=128, camera_widths=128,
                                 control_freq=20, ignore_done=True)
        try:
            for kind in KINDS:
                row = cases[task, kind]
                context = contexts[row["context_id"]]
                physics, = load_fields(context, ["simulator_state"])
                actions, truth = load_fields(row, ["future_actions", "observation.state"])
                assert truth.shape == (129, 8) and actions.shape == (128, 7)
                record = dict(task=task, kind=kind, sample=row["sample_id"], context=row["context_id"],
                              parent=context["parent_id"], truth=truth[:STEPS+1].tolist(),
                              actions=actions[:STEPS+1].tolist())
                for off in (0, 1):
                    record[str(off)] = replay(env, physics, actions, truth, off)
                rows.append(record)
                print("CF", task, kind, row["sample_id"],
                      [[record[str(o)][m] for m in ("xyz_mae_mm", "fingers_mae_mm")] for o in (0, 1)],
                      flush=True)
        finally:
            env.close()
    metrics = ("xyz_mae_mm", "fingers_mae_mm", "xyz_increment_mae_mm", "fingers_increment_mae_mm")
    means, votes = {}, defaultdict(dict)
    for m in metrics:
        means[m] = [float(np.mean([row[str(o)][m] for row in rows])) for o in (0, 1)]
        for off in (0, 1):
            votes[m][off] = sum(r[str(off)][m] < r[str(1-off)][m] for r in rows)
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(steps=STEPS, metrics_by_offset=means, paired_wins=votes, cases=rows)
    (OUT / "cf_offset.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("means ordered as [t, t+1]", means, "paired wins", dict(votes))


if __name__ == "__main__":
    main()
