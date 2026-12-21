"""Rebuild an isolated V3.7 input for one physically validated demonstration."""

from collections import Counter
import json
import random
from types import FunctionType

import cv2
import h5py
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
import torch

from common import save
from openwam.dataloader.robotwin import RoboTwinDataset
from robopilot_rt37_shared import events, index, verify, visual
from robopilot_rt37_shared.data import Side, spatial
from robopilot_rt37_shared.reader import CAMS
from .labels import encode


def local(fn, **bindings):
    """Supply per-candidate paths to the same indexer without changing module globals."""
    return FunctionType(
        fn.__code__,
        dict(fn.__globals__, **bindings),
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )


def read_capture(root, dataset, unified):
    n = len(unified)
    with h5py.File(root / "capture" / "episode0.hdf5", "r") as f:
        z, frames, jaws = events.read(f)
        assert np.array_equal(
            encode(dataset, dataset._read_raw_actions(f, 0, n)), unified
        )
        for name in CAMS:
            obs = f["observation/" + name]
            k, e, g = (
                obs[key][:].astype(float)
                for key in ("intrinsic_cv", "extrinsic_cv", "cam2world_gl")
            )
            assert len(obs["rgb"]) == n and np.max(abs(k - k[0])) < 1e-6
            assert np.max(abs(e @ g - np.diag([1.0, -1.0, -1.0, 1.0])[:3])) < 5e-6
            if name == "head_camera":
                assert np.max(abs(e - e[0])) < 1e-6
            else:
                prefix = name.split("_")[0]
                p = f[f"endpose/{prefix}_endpose"][:]
                r = Rotation.from_quat(p[:, [4, 5, 6, 3]]).as_matrix()
                tcp = p[:, :3] + 0.12 * r[:, :, 0]
                assert np.max(abs(z[prefix + "_tcp_3d"] - tcp)) < 1e-6
                wrist_r = e[:, :, :3] @ r
                wrist_p = e[:, :, :3] @ p[:, :3, None] + e[:, :, 3:]
                assert (
                    np.max(abs(wrist_r - wrist_r[0])) < 2e-5
                    and np.max(abs(wrist_p - wrist_p[0])) < 2e-5
                )
            for b in obs["rgb"][:]:
                rgb = np.asarray(dataset._decode_jpeg(b))
                assert rgb.shape == (240, 320, 3) and np.array_equal(
                    rgb, cv2.imdecode(np.frombuffer(b, "u1"), 1)
                )
        canvas = np.stack(dataset._read_multiview_frames(f, CAMS, 0, n))
        assert canvas.shape == (n, 384, 320, 3) and canvas.dtype == np.uint8
    return z, frames, jaws, canvas


def rebuild(root, case, stats_path, prompts):
    if not __debug__:
        raise RuntimeError("Input checks require Python without -O")
    for name in ("joint", "proposed"):
        if not json.loads((root / (name + ".json")).read_text())["passed"]:
            raise ValueError("Candidate failed a physical check")
    random.seed(350)
    np.random.seed(350)
    torch.manual_seed(350)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    uid = case.uid
    seen = json.loads(prompts.read_text())
    if len(seen) != 100 or not all(isinstance(p, str) and p.strip() for p in seen):
        raise ValueError("Expected the original seen instructions")
    for directory in ("instructions", "annotations", "states", "manifests"):
        (root / directory).mkdir()
    save(root / "instructions" / "episode0.json", dict(seen=seen))
    dataset = RoboTwinDataset(
        str(root / "capture"),
        split="train",
        task_name=case.task,
        height=384,
        width=320,
        normalization_stats_path=str(stats_path),
        normalize_mode="min-max",
        action_mode="eef",
        num_frames=33,
        video_stride=4,
        window_stride=1,
        multiview=True,
        camera_layout=CAMS,
        embodiment="aloha-agilex",
        variant="clean_50",
        unify_action=True,
        unify_action_map=["0-9", "34-43"],
        filter_static_segments=False,
    )
    unified = np.load(root / "unified.npy", allow_pickle=False)
    n = len(unified)
    assert (
        len(dataset) == n - 1
        and len(dataset._instructions) == 1
        and dataset._color_jitter is None
    )
    z, frames, jaws, canvas = read_capture(root, dataset, unified)
    # Use the production SAM2/optical-flow annotations. Simulation masks remain separate.
    proposals = visual.proposals(z, events.tracks(z), Counter())
    model = events.Segmenter("cuda") if proposals else None
    seq, stats = events.plans(z, frames, model, jaws)
    np.save(root / "states" / (uid + ".npy"), unified)
    save(root / "states" / (uid + ".json"), seen)
    save(
        root / "annotations" / (uid + ".json"),
        dict(episode_uid=uid, segments=seq, checks=stats, revision=events.REV),
    )
    np.savez_compressed(root / "annotations" / (uid + ".npz"), **z)
    side = Side(uid, seq, z)

    def lookup(key):
        assert key == uid
        return side, seq

    row = dict(episode_uid=uid, task_name=case.task, episode_length=n)
    windows, metadata, segments = local(index.one, D=root, side=lookup)(row)
    assert len(windows) == len(metadata) == n - 1
    local(verify.per_episode, side=lookup)([windows])
    mask = np.zeros(80, dtype=bool)
    mask[np.r_[0:10, 34:44]] = True
    sep = 0
    for j, w in enumerate(windows.to_pylist()):
        assert w["t"] == j
        s = dataset._build_sample(0, j)
        valid = min(n - 1 - j, 32)
        assert any(p in s["prompt"] for p in seen)
        assert np.array_equal(
            np.stack(s["video"]), canvas[np.minimum(n - 1, j + np.arange(0, 33, 4))]
        )
        assert np.array_equal(s["proprio"].numpy(), unified[j : j + 1])
        assert np.array_equal(
            s["action"].numpy(), unified[np.minimum(n - 1, j + np.arange(1, 33))]
        )
        assert np.array_equal(s["proprio_mask"].numpy()[0], mask)
        assert np.array_equal(
            s["action_mask"].numpy(), (np.arange(32)[:, None] < valid) & mask
        )
        assert np.array_equal(s["video_mask"].numpy(), np.arange(0, 33, 4) <= valid)
        features = spatial(w, side, seq)
        verify.check(
            w, dict(s, **{k: torch.from_numpy(v) for k, v in features.items()})
        )
        for anchor, step in enumerate((16, 32)):
            if valid < step:
                assert not features["future_gpm_valid"][anchor].any()
        sep += int(features["future_gpm_valid"].any())
    pq.write_table(windows, root / "manifests" / "windows.parquet")
    pq.write_table(metadata, root / "manifests" / "sampling_metadata.parquet")
    save(root / "manifests" / "segments.json", segments)
    return dict(
        frames=n,
        images=n * 3,
        windows=len(windows),
        sep_windows=sep,
        plans=len(seq),
        reference_masks=len(side.masks),
        quality=dict(Counter(windows["quality"].to_pylist())),
    )
