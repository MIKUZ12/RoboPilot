"""Recorded demonstration access and same-trajectory LeRobot alignment for round one."""

import io
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/idm-wrist-r1"
TASK = "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy"
RAW = ROOT / "dataset/libero_10" / (TASK + "_demo.hdf5")
PI = ROOT / "dataset/physical-intelligence-libero"
VIEWS = ("agentview_rgb", "eye_in_hand_rgb")
SEED = 173
HORIZON = 16


def write_json(name, payload, directory=OUT):
    target = directory / name
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(target)


class Demo:
    def __init__(self, number, *, raw=RAW, load_images=True):
        self.number = number
        with h5py.File(raw) as store:
            group = store[f"data/demo_{number}"]
            obs = group["obs"]
            self.actions = group["actions"][:]
            self.states = group["states"][:]
            self.proprio = np.column_stack([obs[key][:] for key in ("ee_pos", "ee_ori", "gripper_states")]).astype("float32")
            self.images = {key: obs[key][:] for key in VIEWS} if load_images else {}
            self.xml = group.attrs["model_file"]
            self.env_args = json.loads(store["data"].attrs["env_args"])
        self.length = len(self.actions)

    def future_views(self, j):
        # A partial last window is edge-padded only beyond the end of the demonstration.
        idx = np.minimum(j + np.arange(1, HORIZON + 1), self.length - 1)
        return {key: self.images[key][idx] for key in VIEWS}

    def current(self, j):
        return {key: self.images[key][j] for key in VIEWS}


def first_close(actions):
    closing = actions[:, 6] > 0
    starts = np.flatnonzero(closing[:-1] & closing[1:])
    return int(starts[0]) if len(starts) else None


def match_pi():
    import pyarrow.parquet as pq
    from scipy.spatial.distance import cdist

    file = next(PI.glob("data/*/*.parquet"))
    table = pq.read_table(file)
    pi = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
    scores = []
    with h5py.File(RAW) as store:
        for name, group in store["data"].items():
            raw = group["actions"][:]
            # First six controls identify motion even if a converter recodes the gripper.
            distances = cdist(pi[:, :6], raw[:, :6], metric="chebyshev")
            scores.append((float(distances.min(axis=1).mean()), name))
        scores.sort()
        group = store["data"][scores[0][1]]
        raw = group["actions"][:]
        dist = cdist(pi[:, :6], raw[:, :6], metric="chebyshev")
        # Greedily match in time order, retaining duplicates/pauses when they exist.
        matched = []
        for row in dist:
            start = matched[-1] + 1 if matched else 0
            choices = np.flatnonzero(row[start:] <= 1e-5)
            if not len(choices):
                continue
            matched.append(int(start + choices[0]))
        stats = {}
        pi_state = np.asarray(table["state"].to_pylist())
        if len(matched) == len(pi):
            obs = group["obs"]
            raw_state = np.column_stack([obs[k][:] for k in ("ee_pos", "ee_ori", "gripper_states")])
            stats["max_action_difference_xyzrot"] = float(np.max(np.abs(raw[matched, :6] - pi[:, :6])))
            stats["max_gripper_difference"] = float(np.max(np.abs(raw[matched, 6] - pi[:, 6])))
            stats["max_state_difference"] = float(np.max(np.abs(raw_state[matched] - pi_state)))
            interior = np.arange(1, len(pi)-1)
            raw_indices = np.asarray(matched)[interior]
            stats["pi_state_vs_hdf5_shift"] = {}
            for shift in (-1, 0, 1):
                difference = np.abs(pi_state[interior] - raw_state[raw_indices + shift])
                stats["pi_state_vs_hdf5_shift"][str(shift)] = dict(
                    position_mae_m=float(difference[:, :3].mean()), fingers_mae_m=float(difference[:, 6:].mean()))
            stats["removed_raw_indices"] = sorted(set(range(len(raw))) - set(matched))
            jumps, counts = np.unique(np.diff(matched), return_counts=True)
            stats["stride_histogram"] = {int(v): int(n) for v, n in zip(jumps, counts)}
            # Geometric registration only. The LeRobot conversion can rerender/compress images.
            trial = len(matched) // 2
            for key, field in zip(VIEWS, ("image", "wrist_image")):
                pic = np.asarray(Image.open(io.BytesIO(table[field][trial].as_py()["bytes"])).convert("RGB"))
                raw_pic = obs[key][matched[trial]]
                errors = {}
                for label, image in (("identity", raw_pic), ("vertical", raw_pic[::-1]),
                                      ("horizontal", raw_pic[:, ::-1]), ("both", raw_pic[::-1, ::-1])):
                    image = np.asarray(Image.fromarray(image).resize((pic.shape[1], pic.shape[0])))
                    errors[label] = float(np.abs(image.astype(float) - pic).mean())
                stats[f"{key}_orientation_mae_255"] = errors
        report = dict(pi_file=file.name, raw_demo=scores[0][1], raw_frames=len(raw), pi_frames=len(pi),
                      ordered_matches=len(matched), best_mean_error=scores[0][0], runner_up=scores[1],
                      timestamps_first=table["timestamp"][:3].to_pylist(), **stats)
    write_json("frame_match.json", report)
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    match_pi()
