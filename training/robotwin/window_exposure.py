"""Recover deterministic window exposure counts without opening RGB or instantiating any model."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from robopilot.sampling import BUCKETS
from v36_sampling import WindowSampler


class Manifest:
    def __init__(self, file):
        self.table = pq.read_table(file, columns=['quality', 'left_entity', 'right_entity',
                                                   'left_plan_id', 'right_plan_id'])

    def __len__(self):
        return len(self.table)


def replay(manifest, record):
    doc = json.loads(Path(record).read_text())
    c = doc['config']
    t = c['training']
    world = doc['ranks']
    data = Manifest(manifest)
    labels = data.table['quality'].to_numpy()
    guided = ((data.table['left_plan_id'].to_numpy() > 0) |
              (data.table['right_plan_id'].to_numpy() > 0))
    assert np.array_equal(guided, np.isin(labels, ('Core', 'Transition')))
    counts = np.zeros(len(data), dtype=int)
    sampler = WindowSampler(data, c['sampling'], 0, world, t['batch'], t['seed'])
    assert sampler.steps == doc['steps_per_epoch'] == 4295
    assert sampler.n == sampler.steps * t['batch'] * world == 549760
    epochs = []
    for epoch in range(t['epochs']):
        sampler.epoch = epoch
        # Concatenate the 16 disjoint strides of the original global order.
        n = np.zeros_like(counts)
        for rank in range(world):
            sampler.rank = rank
            ids = np.fromiter(iter(sampler), dtype=np.int64)
            n += np.bincount(ids, minlength=len(counts))
        assert n.sum() == sampler.n
        if epoch == 0:
            first = n
        counts += n
        epochs.append(int((n > 0).sum()))
    out = {}
    for key in BUCKETS:
        m = labels == key
        s = counts[m]
        out[key] = dict(rows=len(s), epoch_draws=int(first[m].sum()), total_draws=int(s.sum()),
                        mean_draws=round(float(s.mean()), 4), median_draws=float(np.median(s)),
                        min_draws=int(s.min()), max_draws=int(s.max()), seen_once_or_more=int((s > 0).sum()),
                        never_seen=int((s == 0).sum()))
    return dict(reconstructed=True, source='Frozen manifest, seed and deterministic per-rank index sampler',
                windows=len(data), total=int(counts.sum()), unique=int((counts > 0).sum()),
                guided_candidates=int(guided.sum()), guided_draws=int(counts[guided].sum()),
                first_pass_unique=epochs[0], unique_by_epoch=epochs, groups=out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('record', type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.manifest, a.record), indent=2))
