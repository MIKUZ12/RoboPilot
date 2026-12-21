"""Static, achromatic lights for the three RGB cameras. All splits here are training data."""

import hashlib
from pathlib import Path

import numpy as np

CAMERAS = ("head_camera", "left_camera", "right_camera")
SOURCE = np.array([[0.5] * 3, [1.0] * 3, [1.0] * 3], dtype="f")
METRICS = (
    "eef_abs",
    "arm_abs",
    "calibration_abs",
    "actor_pixels",
    "depth_pixels",
    "clean_mae",
    "clean_hot",
    "clean_tile16",
    "relit_mae",
)
# Per-camera thresholds for an independent replay of the original source vs. shipped JPEG.
# A single failing view rejects the full episode. These are QC heuristics for renderer drift.
LIMITS = (1e-5, 1e-5, 1e-5, 0, 0, 2.0, 0.002, 10.0)
VERSION = "rt37-neutral-clean-v1"


def lamps(uid):
    key = hashlib.sha256((VERSION + ":350:" + uid).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:16], "little"))
    y = rng.random((3, 3)) @ np.array([0.2126, 0.7152, 0.0722])
    return np.repeat(y[:, None], 3, axis=1).astype("f")


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def judge(stats, n, success, consumed):
    if not (
        stats.shape == (n, 3, len(METRICS))
        and np.isfinite(stats).all()
        and np.min(stats) >= 0
    ):
        raise ValueError("Incomplete illumination measurements")
    top = stats.max(axis=(0, 1))
    reasons = [k for k, m, v in zip(METRICS, LIMITS, top) if v > m]
    if not success:
        reasons.append("native")
    if not consumed:
        reasons.append("paths")
    if stats[:, :, -1].mean() < 0.25:
        reasons.append("no_change")
    return reasons


def unpack(raw, n):
    """Read a complete, already hash-verified JPEG stream as memoryviews, frame then camera."""
    import io

    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        offsets = f["offsets"]
        data = f["data"]
    if not (
        offsets.dtype == np.int64
        and offsets.shape == (3 * n + 1,)
        and offsets[0] == 0
        and data.ndim == 1
        and data.dtype == np.uint8
        and offsets[-1] == len(data)
        and np.all(np.diff(offsets) > 2)
    ):
        raise ValueError("Bad relighting stream")
    return offsets, memoryview(data)
