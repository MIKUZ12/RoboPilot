"""Use the training codec for diagnostics and controller commands. No sampler or optimizer."""

import hashlib
from pathlib import Path

import h5py
import numpy as np
from openwam.dataloader.robotwin import (
    RoboTwinDataset,
    Normalizer,
    YAML_TO_NORM_MODE,
    load_mode_stats,
    parse_unify_spec,
    map_to_unify,
    UNIFY_DIM,
)
from benchmarks.utils.action_conversion import eef20d_to_ee16d
from .protocol import angle

STATS = "robotwin_demo_clean_openwam_legacy_stats.npy"


def training_states(eef, stats_path):
    """Convert measured 16D world poses to the exact min-max 20D and unified 80D convention."""
    if (
        eef.ndim != 2
        or eef.shape[1] != 16
        or len(eef) < 2
        or not np.isfinite(eef).all()
    ):
        raise ValueError("Invalid measured pose sequence")
    reader = object.__new__(RoboTwinDataset)
    stats = load_mode_stats(str(stats_path), "eef")
    reader._normalizer = Normalizer(mode=YAML_TO_NORM_MODE["min-max"], stats=stats)
    dst = parse_unify_spec(["0-9", "34-43"], UNIFY_DIM)
    reader._unify_dst_index = dst
    assert UNIFY_DIM == 80 and dst[[2, 12]].tolist() == [2, 36]
    cols = {}
    for name, offset in (("left", 0), ("right", 8)):
        cols[f"endpose/{name}_endpose"] = eef[:, offset : offset + 7]
        cols[f"endpose/{name}_gripper"] = eef[:, offset + 7]
    raw = reader._read_eef_actions(cols, 0, len(eef))
    return reader, raw


def encode(reader, raw):
    unified, mask = map_to_unify(
        reader._normalizer.normalize(raw), reader._unify_dst_index, UNIFY_DIM
    )
    if not (
        np.isfinite(unified).all()
        and np.array_equal(np.flatnonzero(mask), reader._unify_dst_index)
    ):
        raise ValueError("Invalid unified actions")
    return unified


def commands(reader, unified):
    """Decode t+1 to t+32 and discard all tail padding before issuing actions."""
    out = []
    for start in range(0, len(unified) - 1, 32):
        ids = np.minimum(len(unified) - 1, start + np.arange(1, 33))
        decoded = reader.denormalize_action(unified[ids])
        out.extend(eef20d_to_ee16d(row) for row in decoded[: len(unified) - 1 - start])
    cmd = np.asarray(out, dtype=float)
    if cmd.shape != (len(unified) - 1, 16) or not np.isfinite(cmd).all():
        raise ValueError("Bad controller command sequence")
    return cmd


def assess(root, stats_path):
    with np.load(root / "joint.npz", allow_pickle=False) as data:
        eef = data["eef"]
    reader, raw = training_states(eef, stats_path)
    lo, hi = (
        np.asarray(reader._normalizer.stats[k], dtype="f") for k in ("min", "max")
    )
    excess = np.maximum(lo - raw, raw - hi)
    info = {
        "oor_values": int(np.count_nonzero(excess > 1e-7)),
        "z_excess_mm": float(1000 * excess[:, [2, 12]].max(initial=0)),
    }
    if info["oor_values"]:
        return dict(info, passed=False, reason="action_range")
    unified = encode(reader, raw)
    restored = reader.denormalize_action(unified)
    decoded = np.asarray([eef20d_to_ee16d(x) for x in restored], float)
    a, b = (v.reshape(-1, 8) for v in (decoded, eef))
    info.update(
        position_mm=float(np.linalg.norm(a[:, :3] - b[:, :3], axis=-1).max() * 1000),
        rotation_deg=float(angle(a[:, 3:7], b[:, 3:7]).max()),
        gripper_error=float(abs(a[:, 7] - b[:, 7]).max()),
    )
    if (
        info["position_mm"] >= 0.02
        or info["rotation_deg"] >= 0.01
        or info["gripper_error"] >= 2e-5
    ):
        return dict(info, passed=False, reason="round_trip")
    cmd = commands(reader, unified)
    assert np.array_equal(cmd, decoded[1:])
    np.save(root / "unified.npy", unified)
    np.save(root / "proposed.npy", cmd)
    return dict(
        info,
        passed=True,
        reason="pass",
        commands=len(cmd),
        command_sha256=hashlib.sha256(cmd.tobytes()).hexdigest(),
    )


def controls(case, root, source, stats_path, state_file):
    """Matched original and clipped-label controls. Neither can produce a candidate."""
    with h5py.File(Path(source), "r") as f:
        eef = np.column_stack(
            [
                np.column_stack(
                    [f[f"endpose/{arm}_endpose"][:], f[f"endpose/{arm}_gripper"][:]]
                )
                for arm in ("left", "right")
            ]
        )
    reader, raw = training_states(eef, stats_path)
    original = encode(reader, raw)
    if not np.array_equal(original, np.load(state_file, allow_pickle=False)):
        raise ValueError("Original Clean trajectory does not match the training state")
    # Diagnostic control only. Shift in meters before normalization and clipping.
    xyz = raw[:, [0, 1, 2, 10, 11, 12]].reshape(len(raw), 2, 3).astype(float)
    ramp = np.minimum(1, np.linalg.norm(xyz - xyz[:1], axis=-1) / 0.05)
    shifted = raw.copy()
    shifted[:, [2, 12]] -= ramp * case.drop_mm / 1000
    limited = encode(reader, shifted)
    assert not np.delete(original - limited, [2, 36], axis=1).any()
    for name, x in (("clean", original), ("limited", limited)):
        np.save(root / (name + ".npy"), commands(reader, x))
