"""Recover finger-pad geometry from saved Val controls without model inference."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from diagnose_b1_place import initialize
from idm_book_data import Demo, ROOT, write_json
from idm_book_sim import ContactTrace, make_env, state8
from vta_val_reference import check_val


ORIGINAL = ROOT / "experiments/b1-mlp265-OnC6F7o7"
EXPERT = ROOT / "experiments/b1-placement-MEDRchx6"


def read(path):
    return json.loads(path.read_text())


def recover(demo, env, saved):
    obs = initialize(env, demo)
    trace = ContactTrace(env)
    cam = env.sim.model.camera_name2id("agentview")
    position = trace.data.cam_xpos[cam].copy()
    axes = trace.data.cam_xmat[cam].reshape(3, 3).copy() * [1, -1, -1]
    focal = 64 / np.tan(np.deg2rad(trace.model.cam_fovy[cam]) / 2)
    # The black book's body origin is at its base. The box center is the
    # geometric center used for distance, while the body origin validates replay.
    book_geom, = trace.book_geoms
    assert trace.model.geom_type[book_geom] == mujoco.mjtGeom.mjGEOM_BOX
    eef, book, pad, width = [], [], [], []
    error = np.zeros(3)
    for row in saved:
        if "action" in row:
            obs, *_ = env.step(np.clip(row["action"], -1, 1))
        state = state8(obs)
        eef.append(state[:3])
        book.append(trace.data.geom_xpos[book_geom].copy())
        pad.append(np.mean([trace.data.geom_xpos[g] for g in trace.pad_side], axis=0))
        width.append(abs(float(state[-2] - state[-1])))
        error = np.maximum(error, [np.max(np.abs(eef[-1] - row["eef"])),
                                   np.max(np.abs(trace.data.xpos[trace.book_id] - row["book"])),
                                   abs(width[-1] - row["width_m"])])
    assert np.max(error) < 1e-5, (demo.number, error)
    return (*map(np.asarray, (eef, book, pad, width)), position, axes, focal, error)


def projection(xyz, position, axes, focal):
    camera = (xyz - position) @ axes
    assert np.all(camera[..., 2] > 0)
    return 63.5 + focal * camera[..., :2] / camera[..., 2:]


def ratios(live, reference, axes):
    rows = []
    for start in (0, 16, 32, 48):
        end = start + 16
        if end >= len(live):
            break
        pred = 100 * (live[end] - live[start]) @ axes
        gt = 100 * (reference[end] - reference[start]) @ axes
        rows.append(dict(start=start, end=end, displacement_cm=pred.tolist(),
                         expert_displacement_cm=gt.tolist(),
                         axis_ratio=[float(p / g) if abs(g) >= .1 else None for p, g in zip(pred, gt)],
                         projection_ratio=float(pred @ gt / (gt @ gt)),
                         norm_ratio=float(np.linalg.norm(pred) / np.linalg.norm(gt))))
    return rows


def measure(demo, env, folder):
    source = read(folder / "trajectory.json")
    metrics = read(folder / "metrics.json")
    controls = source["controls"]
    assert controls and all(row["t"] == t for t, row in enumerate(controls, 1))
    eef, book, pad, width, position, axes, focal, replay_error = recover(
        demo, env, [source["initial"]] + controls[:128])
    ref = demo.proprio[:len(eef), :3]
    uv_error = projection(eef, position, axes, focal) - projection(ref, position, axes, focal)
    xyz_err_camera = 100 * (eef - ref) @ axes
    pad_error = 100 * (pad - book)
    distance_xyz = np.linalg.norm(pad_error, axis=1)
    distance_xy = np.linalg.norm(pad_error[:, :2], axis=1)
    grip = np.asarray([row["action"][-1] for row in controls])
    t_close = next((i for i, g in enumerate(grip, 1) if g > 0), None)
    t_sustained = next((i for i in range(1, len(grip)) if grip[i - 1] > 0 and grip[i] > 0), None)
    raw_expert = read(EXPERT / f"demo{demo.number}" / "expert.json")
    expert_t_close = next(row["t"] for row in raw_expert["rows"] if row["action"][-1] > 0)
    first_bilateral = next((row["t"] for row in controls if row["bilateral"]), None)

    def point(t):
        return dict(t=t, uv_px=uv_error[t].tolist(), uv_distance_px=float(np.linalg.norm(uv_error[t])),
                    depth_error_cm=float(xyz_err_camera[t, 2]),
                    cross_axis_error_cm=float(np.linalg.norm(xyz_err_camera[t, :2])),
                    pad_minus_book_xyz_cm=pad_error[t].tolist(),
                    pad_book_distance_cm=float(distance_xyz[t]), pad_book_xy_cm=float(distance_xy[t]),
                    pad_world_z_cm=float(100 * pad[t, 2]), width_mm=float(1000 * width[t]),
                    gripper_command=float(grip[t - 1]) if t else None)

    return dict(demo=demo.number, checkpoint=metrics["checkpoint"], source=str(folder),
                first_close=t_close, first_sustained_close=t_sustained, expert_first_close=expert_t_close,
                first_close_geometry=point(t_close) if t_close and t_close < len(eef) else None,
                before_first_close=point(t_close - 1) if t_close and t_close < len(eef) else None,
                closest_xyz=point(int(np.argmin(distance_xyz))), closest_xy=point(int(np.argmin(distance_xy))),
                closest_xyz_to_80=point(int(np.argmin(distance_xyz[:81]))),
                uv_distance_first_80=dict(mean=float(np.linalg.norm(uv_error[:81], axis=1).mean()),
                                          maximum=float(np.linalg.norm(uv_error[:81], axis=1).max())),
                actual_and_expert_displacement=ratios(eef, ref, axes), checkpoints_time=metrics["steps"],
                grasp=metrics["grasp"], first_bilateral=first_bilateral,
                first_lift=metrics["summary"]["first_lift_bilateral"], place=metrics["place"],
                height_cm=metrics["peak_height_cm"], height_t=metrics["summary"]["peak_t"],
                collision=metrics["collision"], peak_force_n=metrics["peak_force_n"],
                first_collision_t=metrics["first_collision"]["t"] if metrics["first_collision"] else None,
                camera=dict(position=position.tolist(), axes_right_down_forward=axes.tolist(), focal_px=focal),
                distance_reference="mean Panda finger-pad centers minus black book collision-box center",
                max_replay_error_m=dict(zip(("eef", "book_body_origin", "finger_width"), replay_error.tolist())),
                trajectory=[point(t) for t in range(len(eef))],
                montages=metrics["montages"])


def main(root, episode):
    check_val(episode)
    demo = Demo(episode)
    env = make_env()
    cases = []
    try:
        for step in (1000, 1500, 2000):
            run_root = ORIGINAL if step == 2000 else root
            folder = run_root / "closed" / str(step) / "cfg1" / f"demo{episode}"
            cases.append(measure(demo, env, folder))
    finally:
        env.close()
    write_json(f"grasp_geometry_demo{episode}.json", cases, root)
    for case in cases:
        print(case["demo"], case["checkpoint"], case["first_close"], case["grasp"],
              case["closest_xyz_to_80"]["pad_book_distance_cm"], case["max_replay_error_m"], flush=True)


def expert_reference(root, episode):
    check_val(episode)
    demo = Demo(episode)
    expert = read(EXPERT / f"demo{episode}" / "expert.json")
    rows = expert["rows"]
    close = next(row["t"] for row in rows if row["action"][-1] > 0)
    first_lift = expert["summary"]["first_lift_bilateral"]
    env = make_env()
    try:
        eef, book, pad, width, *_, replay_error = recover(
            demo, env, [expert["summary"]["initial"]] + rows[:128])
    finally:
        env.close()
    distance = 100 * np.linalg.norm(pad - book, axis=1)
    coordinates = 100 * (pad - book)
    moments = sorted({close, first_lift, int(np.argmin(distance[:81]))})
    reference = dict(episode=episode, close=close, first_lift=first_lift,
                     hdf5_replay_max_eef_error_m=float(np.max(np.abs(eef - demo.proprio[:129, :3]))),
                     replay_error_m=replay_error.tolist(),
                     moments=[dict(t=t, pad_minus_book_xyz_cm=coordinates[t].tolist(),
                                   pad_world_z_cm=float(100 * pad[t, 2]),
                                   distance_cm=float(distance[t]), width_mm=float(1000 * width[t]))
                              for t in moments])
    write_json(f"expert_grasp_geometry_demo{episode}.json", reference, root)
    print(reference, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("episode", type=int, choices=(14, 22, 43))
    parser.add_argument("--expert-reference", action="store_true")
    args = parser.parse_args()
    if args.expert_reference:
        expert_reference(args.root, args.episode)
    else:
        main(args.root, args.episode)
