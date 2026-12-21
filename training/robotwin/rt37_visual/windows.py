"""Recompute Clean window coverage and one optional matched redistribution.

This is an offline CPU audit. It does not instantiate a model, decode images or start a trainer.
It uses the exact ordered Clean manifest, annotations, HDF5 and native sampler.
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from .guard import EPOCHS, RANKS, RULE, N, digest, table_digest

ARMS = ("left", "right")
BUCKETS = ("Core", "Transition", "Conflict", "NoGuidance")


def window_flags(gripper, tcp, frozen):
    """Protect actions through 24 steps from opening and 16 from closing, including both arms."""
    if gripper.ndim != 2 or gripper.shape[1] != 2 or tcp.shape != (*gripper.shape, 3):
        raise ValueError("Expected synchronized dual-arm data")
    n = len(tcp) - 1
    first = np.arange(n)
    last = np.minimum(first + 32, n)
    change = np.diff((gripper < 0.5).astype("i1"), axis=0)

    def contains(mask, lag=0):
        count = np.r_[0, mask.any(axis=1).cumsum()]
        return count[last] > count[np.maximum(0, first - lag)]

    grip = contains(change != 0)
    protect = contains(change < 0, 24) | contains(change > 0, 16) | frozen
    moving = contains(np.linalg.norm(np.diff(tcp, axis=0), axis=-1) > 0.001)
    return last - first, grip, protect, moving


def inspect_episode(job):
    import h5py
    from rt37_cos10.data import side, spatial
    from rt37_cos10.stage import HDF

    from robopilot_rt37_shared.reader import D

    uid, rows = job
    n = len(rows)
    with h5py.File(HDF / (uid + ".hdf5"), "r") as h:
        gripper = np.column_stack([h["endpose/" + arm + "_gripper"][:] for arm in ARMS])
    with np.load(D / "annotations" / (uid + ".npz"), allow_pickle=False) as f:
        tcp = np.stack([f[arm + "_tcp_3d"] for arm in ARMS], axis=1)
    sc, seq = side(uid)
    if not (len(tcp) == n + 1 == sc.n):
        raise ValueError(f"Length mismatch {uid}")
    k, grip, protect, moving = window_flags(gripper, tcp, False)
    outside = np.zeros(n, bool)
    long = np.zeros(n, bool)
    sep = np.zeros(n, bool)
    for t, row in enumerate(rows):
        if row["episode_uid"] != uid or row["t"] != t:
            raise ValueError(f"Unordered windows {uid}")
        labels = spatial(row, sc, seq)
        valid = labels["future_gpm_valid"]
        if valid[..., 32:, :].any() or valid[np.array([16, 32]) > k[t]].any():
            raise ValueError(f"Invalid future target {uid} at {t}")
        sep[t] = valid.any()
        x = labels["entity_paths"][labels["point_present"]]
        outside[t] = ((x < -0.5) | (x >= [319.5, 255.5])).any()
        for arm in ARMS:
            pid = row[arm + "_plan_id"]
            if pid:
                segment = seq[pid - 1]
                if row[arm + "_segments"] == 2:
                    segment = seq[segment["next_id"] - 1]
                long[t] |= segment["hi"] > t + 32
    return k, grip, protect, moving, outside, long, sep


def scan(table, workers):
    from rt37_cos10.stage import samples

    episodes = sorted(samples(), key=lambda r: r["episode_uid"])
    lengths = np.asarray([r["episode_length"] - 1 for r in episodes], int)
    if lengths.sum() != len(table) or len(table) != 549787:
        raise ValueError("Expected the original 549,787 Clean windows")
    offsets = lengths.cumsum() - lengths

    def jobs():
        for episode, start, n in zip(episodes, offsets, lengths):
            yield episode["episode_uid"], table.slice(int(start), int(n)).to_pylist()

    if workers == 1:
        results = list(map(inspect_episode, jobs()))
    else:
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            results = list(pool.map(inspect_episode, jobs(), chunksize=4))
    k, grip, protect, moving, outside, long, sep = map(np.concatenate, zip(*results))
    arm = sum(
        (1 << j) * (table[a + "_plan_id"].to_numpy() > 0).astype(int)
        for j, a in enumerate(ARMS)
    )
    obj = (
        table["left_reference_present"].to_numpy()
        | table["right_reference_present"].to_numpy()
    )
    q = table["quality"].to_numpy()
    ep = np.repeat(np.arange(len(lengths)), lengths)
    frozen = table["task_name"].to_numpy() == "hanging_mug"
    group = (ep * 4 + arm) * 16 + 8 * outside + 4 * grip + 2 * long + moving
    src = (q == "Core") & (k < 16)
    dst = (q == "Transition") & (k == 32) & ~obj
    if obj[src].any() or not protect[grip].all():
        raise ValueError("Unexpected object or gripper state on candidate windows")
    return dict(
        q=q,
        k=k,
        sep=sep,
        ep=ep,
        src=src,
        dst=dst,
        group=group,
        protect=protect,
        frozen=frozen,
    )


def orders(ds, config):
    from rt37_cos10.data import DrawSampler

    s = DrawSampler(ds, config["sampling"], 0, 1, 128, 350)
    a = np.empty((EPOCHS, N), dtype="<i4")
    for epoch in range(EPOCHS):
        s.epoch = epoch
        x = np.fromiter(s, dtype=[("i", "<i4"), ("d", "<i8")])
        if not np.array_equal(x["d"], epoch * N + np.arange(N)):
            raise ValueError("Unexpected draw IDs")
        a[epoch] = x["i"]
    return a


def apportion(counts, limits, total):
    """Near-proportional integer allocation with upper bounds and stable tie breaking."""
    assert limits.sum() >= total and (limits >= 0).all()
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.minimum(counts * mid, limits).sum() <= total:
            lo = mid
        else:
            hi = mid
    exact = np.minimum(limits, counts * lo)
    assigned = np.floor(exact).astype(int)
    order = np.argsort(-(exact - assigned), kind="stable")
    additional = total - assigned.sum()
    if additional:
        eligible = order[assigned[order] < limits[order]]
        assigned[eligible[:additional]] += 1
    assert assigned.sum() == total and (assigned <= limits).all()
    return assigned


def balanced_occurrences(positions, order, count, rng):
    """One occurrence per distinct row per pass. Shuffle ties to avoid early-episode bias."""
    if count == 0:
        return positions[:0]
    shuffled = rng.permutation(positions)
    _, inv, counts = np.unique(order[shuffled], return_inverse=True, return_counts=True)
    grouped = np.argsort(inv.ravel(), kind="stable")
    depth = np.empty_like(grouped)
    depth[grouped] = np.arange(len(grouped)) - np.repeat(
        np.cumsum(counts) - counts, counts
    )
    return shuffled[np.argsort(depth, kind="stable")[:count]]


def redistribute(before, epoch, flags):
    """Match within each demo, arm set and visibility/motion stratum. Preserve every protected draw."""
    src, dst, group, skip, protect = [
        flags[k] for k in ("src", "dst", "group", "frozen", "protect")
    ]
    count = 27488 * (epoch + 1) // EPOCHS - 27488 * epoch // EPOCHS
    after = before.copy()

    def allocate(key, sources, targets, active, ns, limits, budget, salt):
        amounts = apportion(ns[active], limits[active], budget)
        js, jd = key[before[sources]], key[before[targets]]
        for g, z in zip(active, amounts):
            if not z:
                continue
            rng = np.random.default_rng([350, epoch, salt, int(g)])
            left = balanced_occurrences(sources[js == g], before, z, rng)
            right = balanced_occurrences(targets[jd == g], before, z, rng)
            after[left] = before[rng.permutation(right)]

    # Reproduce the preliminary matching order, then keep only the non-mug changes.
    key = group * 3 + np.where(protect, np.where(src, 1, 2), 0)
    left, right = np.flatnonzero(src[before]), np.flatnonzero(dst[before])
    n = int(key.max()) + 1
    ns = np.bincount(key[before[left]], minlength=n)
    nd = np.bincount(key[before[right]], minlength=n)
    limits = np.minimum(3 * ns // 5, nd)
    allocate(key, left, right, np.flatnonzero(limits), ns, limits, count, 6677)
    after[skip[before]] = before[skip[before]]
    kept = np.flatnonzero(before != after)
    n = int(group.max()) + 1
    left = src[before] & ~(protect | skip)[before]
    right = dst[before] & ~(protect | skip)[before]
    ns = np.bincount(group[before[left]], minlength=n)
    nd = np.bincount(group[before[right]], minlength=n)
    limits = np.minimum(3 * ns // 5, nd) - np.bincount(group[before[kept]], minlength=n)
    left[kept] = False
    # Reserve already reused destination occurrences before allocating the remainder.
    used = np.bincount(after[kept], minlength=len(group))
    pos = np.flatnonzero(right)
    dest = pos[np.argsort(before[pos], kind="stable")]
    values, totals = np.unique(before[dest], return_counts=True)
    ordinal = np.arange(len(dest)) - np.repeat(totals.cumsum() - totals, totals)
    right[dest[ordinal < used[before[dest]]]] = False
    allocate(
        group,
        np.flatnonzero(left),
        np.flatnonzero(right),
        np.flatnonzero(limits),
        ns,
        limits,
        count - len(kept),
        26777,
    )
    changed = before != after
    if (
        changed.sum() != count
        or not np.array_equal(group[before], group[after])
        or ((protect | skip)[before[changed]] | (protect | skip)[after[changed]]).any()
        or not (src[before[changed]] & dst[after[changed]]).all()
    ):
        raise ValueError("A matched replacement changed a protected condition")
    return after


def summary(order, f):
    ids = order.ravel()
    counts = np.bincount(ids, minlength=len(f["q"]))
    return dict(
        draws=len(ids),
        distinct=int((counts > 0).sum()),
        order_sha256=digest(ids),
        counts=[int(counts[f["q"] == k].sum()) for k in BUCKETS],
        full=int(counts[f["k"] == 32].sum()),
        valid_sep=int(counts[f["sep"]].sum()),
        short_core=int(counts[f["src"]].sum()),
        protected_draws=int(counts[f["protect"] | f["frozen"]].sum()),
    )


def run(args):
    from rt37_cos10.data import RGBRows

    cfg = yaml.safe_load(
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("rt37_cos10/train.yaml")
        .read_text()
    )
    ds = RGBRows(cfg)
    original = orders(ds, cfg)
    print("Checking spatial supervision and gripper events", len(ds), flush=True)
    f = scan(ds.table, args.workers)
    edited = np.stack([redistribute(x, epoch, f) for epoch, x in enumerate(original)])
    changed = np.flatnonzero((original != edited).ravel())
    a, b = original.ravel(), edited.ravel()
    for x, y in zip(original, edited):
        counts = [np.bincount(z, minlength=len(ds)) for z in (x, y)]
        if (counts[1] > 2 * counts[0]).any():
            raise ValueError("Destination repetition exceeds the per-epoch cap")
    if not np.array_equal(np.unique(a), np.unique(b)) or not np.array_equal(
        f["ep"][a], f["ep"][b]
    ):
        raise ValueError("Window or demonstration coverage changed")
    report = dict(
        baseline=summary(original, f),
        candidate=summary(edited, f),
        rule=RULE,
        reallocated=len(changed),
        buckets=BUCKETS,
        table_sha256=table_digest(ds.table),
    )
    print(json.dumps(report, indent=2))
    if args.schedule:
        args.schedule.parent.mkdir(parents=True, exist_ok=True)
        hashes = [
            [[digest(x[r::RANKS]) for x in (first, last)] for r in range(RANKS)]
            for first, last in zip(original, edited)
        ]
        with args.schedule.open("wb") as fp:
            np.savez_compressed(
                fp,
                rule=RULE,
                table_sha256=report["table_sha256"],
                rank_sha256=np.asarray(hashes),
                source_sha256=digest(a),
                target_sha256=digest(b),
                changes=np.stack([changed, a[changed], b[changed]], axis=1).astype(
                    "<i4"
                ),
            )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument(
        "--schedule", type=Path, help="Save an optional comparison schedule as NPZ"
    )
    args = cli.parse_args()
    if not __debug__ or args.workers < 1:
        raise ValueError("Use normal Python with at least one worker")
    run(args)


if __name__ == "__main__":
    main()
