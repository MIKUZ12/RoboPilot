"""Replay training-time switches on the actual 10-epoch draw order, without decoding RGB.

Counts are per window. A camera-specific switch counts once if any camera takes it.
The optional head geometry uses labels to decide whether to apply it. This audit
counts requests only for that switch. Use rt37_visual.check to exercise the labels.
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from .dataset import VisualRows
from .guard import BATCH, EPOCHS, N, RANKS, GuardedDraws, digest
from .ops import VIEWS, geometry, sample
from .windows import orders


def switches(job):
    op, start, indices = job
    cfg = op.a
    results = np.zeros((len(indices), 8), dtype=bool)
    for j, index in enumerate(indices):
        draw = start + j
        if not op.selected(index, draw):
            continue
        row = results[j]
        row[0] = True
        row[1] = op.request_light(index, draw)
        for camera in VIEWS:
            r = sample(cfg, index, draw, camera)
            row[2] |= r["blur"]
            row[3] |= r["adain"]
            row[4] |= r["fft"]
            params = geometry(cfg, index, draw, camera)
            if params is not None:
                if camera == "cam_high":
                    row[7] = True
                else:
                    row[5] |= params[0] != 1.0
                    row[6] |= params[1] != 0.0
    return results


def counts(op, flags, eligible):
    if (
        flags.shape != (len(eligible), 8)
        or flags.dtype != np.bool_
        or eligible.dtype != np.bool_
    ):
        raise ValueError("Expected one set of boolean decisions per draw")
    chosen, asked, blur, style, fft, crop, rotate, head = flags.T
    photo = chosen & op.a["photometric"]["enabled"]
    noise = chosen & op.a["noise"]["enabled"] & (op.a["noise"]["sigma"] > 0)
    lit = asked & eligible
    values = dict(
        selected=chosen,
        untouched=~chosen,
        photometric=photo,
        noise=noise,
        blur_any=blur,
        adain_any=style,
        fft_any=fft,
        crop_any=crop,
        rotate_any=rotate,
        head_requested=head,
        eligible_light=eligible,
        ask_light=asked,
        light=lit,
        fallback_light=asked & ~eligible,
        all_seven=photo & noise & lit & blur & style & fft & crop,
    )
    return {"draws": len(flags), **{k: int(v.sum()) for k, v in values.items()}}


def ordered(rows, cfg, schedule):
    from rt37_cos10.data import DrawSampler

    if schedule is None:
        return orders(rows, cfg).ravel()
    sampler = DrawSampler(
        rows, cfg["sampling"], 0, RANKS, BATCH, cfg["training"]["seed"]
    )
    guarded = GuardedDraws(sampler, rows, schedule)
    out = np.empty((EPOCHS, N), dtype="<i4")
    for epoch in range(EPOCHS):
        guarded.epoch = epoch
        for rank in range(RANKS):
            guarded.rank = rank
            out[epoch, rank::RANKS] = np.fromiter((i for i, _ in guarded), dtype="<i4")
    if digest(out) != guarded.target:
        raise ValueError("Draw order mismatch")
    return out.ravel()


def replay(rows, order, workers):
    op = rows.ops
    step = 16384
    jobs = (
        (op, start, order[start : start + step]) for start in range(0, len(order), step)
    )
    if workers == 1:
        flags = np.concatenate(list(map(switches, jobs)))
    else:
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            flags = np.concatenate(list(pool.map(switches, jobs)))
    ok = np.array(
        [uid in rows.lights for uid in rows.table["episode_uid"].to_pylist()]
    )[order]
    tasks, codes = np.unique(rows.table["task_name"].to_numpy(), return_inverse=True)
    task_id = codes[order]
    per_task = {}
    for j, task in enumerate(tasks):
        sel = task_id == j
        per_task[str(task)] = counts(op, flags[sel], ok[sel])
    return dict(
        order_sha256=digest(order),
        light_index_sha256=rows.manifest_sha256,
        eligible_episodes=len(rows.lights),
        total=counts(op, flags, ok),
        tasks=per_task,
    )


def main():
    from rt37_cos10.data import RGBRows

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("recipe", type=Path)
    cli.add_argument("--window-schedule", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--output", type=Path, help="Write per-task results as JSON")
    opts = cli.parse_args()
    if opts.workers < 1:
        cli.error("--workers must be positive")
    config = Path(__file__).resolve().parents[1] / "rt37_cos10/train.yaml"
    cfg = yaml.safe_load(config.read_text())
    ds = VisualRows(RGBRows(cfg), opts.recipe)
    order = ordered(ds, cfg, opts.window_schedule)
    print("Replaying augmentation switches for", len(order), "draws", flush=True)
    report = replay(ds, order, opts.workers)
    if opts.output:
        opts.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["total"], indent=2))


if __name__ == "__main__":
    main()
