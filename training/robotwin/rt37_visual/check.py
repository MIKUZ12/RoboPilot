"""Check real Clean inputs without a model, distributed initialization or training."""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .dataset import VisualRows
from .guard import GuardedDraws


def items(samples):
    return samples


def test_keys(sampler, rows):
    """Take the first global batch, one restart and each available action horizon."""
    selected = []
    for rank in range(16):
        sampler.rank = rank
        batch = list(islice(sampler, 8))
        if [d for _, d in batch] != list(range(rank, 128, 16)):
            raise ValueError("Unexpected first batch")
        selected.extend(batch)
    sampler.rank = 7
    sampler.epoch = 4
    sampler.offset = 137
    resume = list(islice(sampler, 8))
    sampler.offset = 0
    if resume != list(islice(sampler, 137 * 8, 138 * 8)):
        raise ValueError("Sampling order changed on resume")
    selected.extend(resume)
    # Actual draw IDs from the first epoch, including non-divisible tail lengths.
    ns = rows.table["t"].to_numpy()
    ends = np.r_[np.flatnonzero(ns[1:] == 0) + 1, len(ns)]
    remaining = np.repeat(ends, np.diff(np.r_[0, ends])) - np.arange(len(ns))
    sampler.epoch = 0
    lengths = {}
    for rank in range(16):
        sampler.rank = rank
        for index, draw in sampler:
            k = min(int(remaining[index]), 32)
            lengths.setdefault(k, (index, draw))
            if len(lengths) == 32:
                break
        if len(lengths) == 32:
            break
    selected.extend(lengths[k] for k in range(1, 33))
    return selected + selected[:8]


def check(recipe, schedule, workers):
    from rt37_cos10.data import DrawSampler, RGBRows

    torch.set_num_threads(1)
    config = Path(__file__).resolve().parents[1] / "rt37_cos10/train.yaml"
    cfg = yaml.safe_load(config.read_text())
    base = RGBRows(cfg)
    ds = VisualRows(base, recipe)
    sampler = DrawSampler(ds, cfg["sampling"], 0, 16, 8, cfg["training"]["seed"])
    if schedule:
        sampler = GuardedDraws(sampler, ds, schedule)
    keys = test_keys(sampler, ds)
    loader = DataLoader(
        ds,
        sampler=keys,
        batch_size=8,
        collate_fn=items,
        num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
    )
    stats = Counter()
    lengths = set()
    early = {}
    for batch in loader:
        for sample in batch:
            key = keys[stats["clips"]]
            raw = base[key]
            on, want, lit, features, reason = ds.metadata(key)
            if set(raw) != set(sample):
                raise ValueError("Sample schema changed")
            for k, x in raw.items():
                if k == "clip":
                    continue
                if features and k in features:
                    x = torch.from_numpy(features[k])
                y = sample[k]
                if isinstance(x, str):
                    equal = x == y
                else:
                    equal = x.dtype == y.dtype and torch.equal(x, y)
                if not equal:
                    raise ValueError(f"Unexpected change to {k} at draw {key}")
            v = sample["clip"]
            if v.dtype != torch.uint8 or v.shape != (9, 384, 320, 3):
                raise ValueError("Bad clip tensor")
            length = int(sample["action_mask"].any(1).sum())
            lengths.add(length)
            if not torch.equal(sample["video_mask"], torch.arange(0, 33, 4) <= length):
                raise ValueError("Temporal mask mismatch")
            last = (length + 3) // 4
            if not torch.equal(v[last:], v[last : last + 1].expand_as(v[last:])):
                raise ValueError("Missing repeated terminal frame")
            if key in early and not torch.equal(v, early[key]):
                raise ValueError("Repeated draw changed")
            if stats["clips"] < 8:
                early[key] = v.clone()
            stats.update(
                clips=1,
                selected=int(on),
                light_requested=int(want),
                relit=int(lit is not None),
            )
            stats["head_" + reason] += 1
    if lengths != set(range(1, 33)) or stats["clips"] != 176:
        raise ValueError("Incomplete temporal boundary check")
    print(
        json.dumps(
            dict(
                checks=stats,
                action_horizons=len(lengths),
                eligible_episodes=len(ds.lights),
                manifest_sha256=ds.manifest_sha256,
                schedule=sampler.stats.get("recipe", "baseline")
                if schedule
                else "baseline",
                training=False,
            ),
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--window-schedule", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    check(args.recipe, args.window_schedule, args.workers)


if __name__ == "__main__":
    main()
