"""Run the frozen, paired book diagnostic; all times below count 20 Hz control steps."""

import argparse
import json

import numpy as np
import torch

from idm_book_data import Demo, HORIZON, OUT, SEED, VIEWS, first_close, write_json
from idm_book_policy import FrozenIDM
from idm_book_sim import ContactTrace, cameras, make_env, start_demo, state8


ARMS = ("A", "B1", "B2")


def emit(name, data, directory=OUT):
    write_json(name + ".json", data, directory)
    print(name, json.dumps(data)[:1100], flush=True)


def stationary_wrist(current, future):
    return {**future, VIEWS[1]: np.repeat(current[VIEWS[1]][None], HORIZON, axis=0)}


def calibration(policy):
    demo = Demo(4)
    close = first_close(demo.actions)
    rows = []
    for j in range(max(0, close-14), close-1, 2):
        latent = policy.encode(demo.current(j), demo.future_views(j))
        predicted = policy.infer(latent, demo.proprio[j], "A")
        row = {"j": j, "prediction": predicted.tolist()}
        for offset in (0, 1):
            truth = demo.actions[j+offset:j+offset+HORIZON]
            abs_err = np.abs(truth-predicted)
            row[str(offset)] = dict(mae7=float(abs_err.mean()), translation_mae=float(abs_err[:, :3].mean()),
                                    gripper_mae=float(abs_err[:, 6].mean()), true_close=first_close(truth),
                                    predicted_close=first_close(predicted))
        rows.append(row)
    emit("model_offset", {"demo": 4, "close_index_in_file": close,
                           "mean_mae7": [float(np.mean([r[str(off)]["mae7"] for r in rows])) for off in (0,1)],
                           "windows": rows})


def invariance(policy):
    demo, donor = Demo(4), Demo(5)
    j = first_close(demo.actions)-8
    current, future = demo.current(j), demo.future_views(j)
    swap = {**future, VIEWS[1]: donor.future_views(first_close(donor.actions)-8)[VIEWS[1]]}
    original = policy.encode(current, future)
    replacement = policy.encode(current, swap)
    diff = (original-replacement).abs()
    mid = diff.shape[-1]//2
    observations = {}
    for arm in ("B2", "A"):
        first = policy.infer(original, demo.proprio[j], arm)
        other = policy.infer(replacement, demo.proprio[j], arm)
        observations[arm] = float(np.max(np.abs(first-other)))
    report = dict(output_max_abs=observations, absolute_tolerance=1e-5, mask_calls=policy.mask_calls,
                  current_latent_max=float(diff[:, :, 0].max()), future_external_max=float(diff[:, :, 1:, :, :mid].max()),
                  future_wrist_max=float(diff[:, :, 1:, :, mid:].max()), demo=4, donor=5, anchor=j, seed=SEED)
    report["passed"] = bool(policy.mask_calls >= 2 and report["future_wrist_max"] > 0
                            and observations["B2"] <= report["absolute_tolerance"])
    emit("invariance", report)
    if not report["passed"]:
        raise RuntimeError("Future-wrist invariance failed; paired B2 execution stopped.")


def offline(policy, demo, offset, *, arms=ARMS, directory=OUT, execution_steps=HORIZON):
    outputs = {arm: [] for arm in arms}
    limit = demo.length - 1
    for j in range(0, limit, execution_steps):
        current, future = demo.current(j), demo.future_views(j)
        clean = policy.encode(current, future)
        static = policy.encode(current, stationary_wrist(current, future)) if "B1" in arms else None
        for arm in arms:
            block = policy.infer(static if arm == "B1" else clean, demo.proprio[j], arm, j//HORIZON)
            outputs[arm].append(block[:execution_steps])
    truth = demo.actions[offset:offset+limit]
    close = first_close(truth)
    reports = {}
    for arm, blocks in outputs.items():
        pred = np.concatenate(blocks)[:limit]
        cosine = []
        for j in range(0, close, execution_steps):
            end = min(j+execution_steps, close)
            target = demo.proprio[end, :3] - demo.proprio[j, :3]
            direction = pred[j:end, :3].sum(axis=0)
            norm = np.linalg.norm(direction)*np.linalg.norm(target)
            if norm > 1e-8:
                cosine.append(float(np.dot(direction,target)/norm))
        predicted_close = first_close(pred)
        reports[arm] = dict(approach_cosine=float(np.mean(cosine)), directional_windows=len(cosine),
                            approach_z_mae=float(np.abs(pred[:close, 2]-truth[:close, 2]).mean()),
                            close_reference=close, close_predicted=predicted_close,
                            close_error=None if predicted_close is None else predicted_close-close)
    np.savez_compressed(directory / f"offline_actions_{demo.number}.npz", truth=truth,
                        **{a: np.concatenate(v)[:limit] for a, v in outputs.items()})
    emit(f"offline_{demo.number}", reports, directory)


def rollout(policy, demo, arm, offset, *, directory=OUT, execution_steps=HORIZON):
    env = make_env()
    try:
        obs = start_demo(env, demo)
        if offset == 1:
            obs, *_ = env.step(demo.actions[0])
            obs = env.set_init_state(demo.states[1])
        trace = ContactTrace(env)
        start = state8(obs)
        width = float(abs(start[-2]-start[-1]))
        initial_rgb_mae = {}
        for key, pic in cameras(obs).items():
            truth = demo.images[key][0].astype(float)
            initial_rgb_mae[key] = float(np.abs(truth-pic.astype(float)).mean())
        chunks = []
        for j in range(0, demo.length-1, execution_steps):
            if arm == "expert":
                actions = demo.actions[j+offset:j+offset+HORIZON]
            else:
                current, future = cameras(obs), demo.future_views(j)
                if arm == "B1":
                    future = stationary_wrist(current, future)
                latents = policy.encode(current, future)
                # Preserve R1 seeds on the 16-step clock, including common anchors in the 8-step ablation.
                actions = policy.infer(latents, state8(obs), arm, j//HORIZON)
            actions = actions[:execution_steps]
            chunks.append(dict(j=j, observed_state=state8(obs).tolist(), actions=actions.tolist()))
            for action in actions[:min(HORIZON, demo.length-1-j)]:
                obs, reward, done, _ = env.step(np.clip(action, -1.0, 1.0))
                trace.record(state8(obs), reward, env.check_success())
                if done:
                    break
            if done:
                break
        summary = trace.summary(width)
        report = dict(demo=demo.number, arm=arm, steps=len(trace.rows), initial_state=start.tolist(),
                      initial_rgb_mae=initial_rgb_mae, summary=summary, chunks=chunks, physical_trace=trace.rows)
        write_json(f"sim_{demo.number}_{arm}.json", report, directory)
        print("ROLLOUT", demo.number, arm, len(trace.rows), summary, flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["preflight", "paired", "expert"])
    parser.add_argument("--demos", type=int, nargs="+", default=[0,1,2,3])
    parser.add_argument("--physical-offset", type=int, choices=[0,1], default=1)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.phase == "expert":
        for number in args.demos:
            rollout(None, Demo(number), "expert", args.physical_offset)
        return
    policy = FrozenIDM()
    if args.phase == "preflight":
        calibration(policy)
        invariance(policy)
        return
    check = json.loads((OUT / "invariance.json").read_text())
    if not check["passed"]:
        raise RuntimeError("Paired experiment requires passing frozen-checkpoint B2 test.")
    for number in args.demos:
        demo = Demo(number)
        if not (OUT / f"offline_{number}.json").exists():
            offline(policy, demo, args.physical_offset)
        for arm in ARMS:
            if not (OUT / f"sim_{number}_{arm}.json").exists():
                rollout(policy, demo, arm, args.physical_offset)


if __name__ == "__main__":
    main()
