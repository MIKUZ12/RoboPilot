"""Compare the first observed fork in public CF pairs with both LIBERO rollouts."""

from collections import defaultdict
from contextlib import ExitStack
from itertools import combinations
import json
import multiprocessing as mp
import tarfile

import numpy as np
from libero.libero.envs.env_wrapper import ControlEnv

from idm_book_sim import ASSETS, state8
from verify_cf_replay_offset import DATA, OUT, load_fields


def fork_pairs():
    selected = json.loads((DATA / "local_subset_4096.json").read_text())["sample_shards"]
    contexts = defaultdict(list)
    for row in map(json.loads, (DATA / "samples.jsonl").read_text().splitlines()):
        kind = row["perturbation"]
        if (row["shard"] in selected and row["task_id"] != 9
                and "gripper" in kind and kind != "random_arm_and_gripper"):
            contexts[row["context_id"]].append(row)
    with ExitStack() as stack:
        tars = {k: stack.enter_context(tarfile.open(DATA / k, "r:")) for k in selected}
        for ctx, rows in sorted(contexts.items()):
            if len(rows) < 2:
                continue
            actions = []
            for row in rows:
                with tars[row["shard"]].extractfile(row["path"]) as member:
                    with np.load(member, allow_pickle=False) as arrays:
                        actions.append(arrays["future_actions"])
            for (r, a), (s, b) in combinations(zip(rows, actions), 2):
                difference = np.flatnonzero(np.any(a != b, axis=1))
                if not len(difference):
                    continue
                k = int(difference[0])
                if 2 <= k <= 28 and np.array_equal(a[:, :6], b[:, :6]) and abs(a[k, 6]-b[k, 6]) > 1:
                    yield r, s, k
                    break


def run_from_fork(conn, env, obs, actions):
    trace = [state8(obs)[-2:]]
    for a in actions:
        obs, *_ = env.step(a.copy())
        trace.append(state8(obs)[-2:])
    conn.send(np.asarray(trace))
    conn.close()


def finger_trace(env, obs, actions):
    # Fork the CPU-only process once per trace. All native physics, Python OSC
    # and gripper state are identical at entry, including hidden integrators.
    context = mp.get_context("fork")
    reader, writer = context.Pipe(duplex=False)
    proc = context.Process(target=run_from_fork, args=(writer, env, obs, actions))
    proc.start()
    writer.close()
    try:
        trace = reader.recv()
    finally:
        reader.close()
        proc.join()
    if proc.exitcode != 0:
        raise RuntimeError(f"LIBERO fork exited with {proc.exitcode}")
    return trace


def onset(a, b, tolerance):
    idx = np.flatnonzero(np.max(np.abs(a - b), axis=1) > tolerance)
    return int(idx[0]) if len(idx) else None


def main():
    by_task = defaultdict(list)
    for r, s, k in fork_pairs():
        by_task[r["task_id"]].append((r, s, k))
    contexts = list(map(json.loads, (DATA / "contexts.jsonl").read_text().splitlines()))
    tasks = json.loads((DATA / "dataset.json").read_text())["tasks"]
    outputs = []
    for task, pairs in sorted(by_task.items()):
        suffix = "_" + tasks[task]["prompt"].replace(" ", "_") + ".bddl"
        bddl, = (ASSETS / "bddl_files/libero_10").glob("*" + suffix)
        env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_offscreen_renderer=False,
                         has_renderer=False, control_freq=20, ignore_done=True)
        try:
            for r, s, k in pairs:
                context = contexts[r["context_id"]]
                boundary, = load_fields(context, ["simulator_state"])
                a, sa = load_fields(r, ["future_actions", "observation.state"])
                b, sb = load_fields(s, ["future_actions", "observation.state"])
                assert np.array_equal(sa[0], sb[0])
                steps = k + 5
                traces = {"recorded": (sa[:steps+1, -2:], sb[:steps+1, -2:])}
                env.seed(173)
                env.reset()
                env.robots[0].gripper.current_action = np.zeros(env.robots[0].gripper.dof)
                obs = env.set_init_state(boundary.copy())
                for off in (0, 1):
                    left = finger_trace(env, obs, a[off:off+steps])
                    right = finger_trace(env, obs, b[off:off+steps])
                    np.testing.assert_array_equal(left[:k-off+1], right[:k-off+1])
                    traces[str(off)] = (left, right)
                readouts = {str(tol): {name: onset(*pair, tol) for name, pair in traces.items()}
                            for tol in (1e-7, 1e-6, 1e-5)}
                outputs.append(dict(task=task, context=context["context_id"], parent=context["parent_id"],
                                    samples=[r["sample_id"], s["sample_id"]], first_different_command=k,
                                    first_different_observation=readouts,
                                    finger_delta_mm={name: (1000*(x-y)).tolist()
                                                     for name, (x, y) in traces.items()}))
                print("FORK", task, context["context_id"], "control", k, readouts["1e-06"], flush=True)
        finally:
            env.close()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cf_branch_timing.json").write_text(json.dumps(outputs, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
