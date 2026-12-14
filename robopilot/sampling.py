"""Deterministic quality and phase stratification before global batch sharding."""
import numpy as np
import pyarrow.parquet as pq
from entity_dataset import EntityDataset
from entities import INDEX

BUCKETS = dict(Core="core", Transition="transition", Conflict="conflict", NoGuidance="no_guidance")


class TrainingRows(EntityDataset):
    def __init__(self, replay=None):
        super().__init__()
        # Match by uid,t in the parent sampler before relying on row order.
        self.replay = replay

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        if self.replay[index]:
            for k, v in sample.items():
                if k.startswith(("entity_", "reference_", "future_gpm_")) or k in (
                        "plan_present", "point_present"):
                    v.zero_()
        return sample


def phase_probs(counts, phase):
    p = counts / counts.sum()
    mix = phase["mixture"]
    cap = phase["max_density_ratio"] * p
    # Clip the mixed distribution, redistributing only to uncapped strata.
    q = (1-mix)*p + mix/len(p)
    for _ in range(len(p)):
        q = np.minimum(q, cap)
        missing = 1-q.sum()
        if missing < 1e-12:
            return q/q.sum()
        free = q < cap
        q[free] += missing*p[free]/p[free].sum()
    raise ValueError("Infeasible density ratio")


class WindowSampler:
    def __init__(self, dataset, cfg, rank, world, batch, seed):
        meta = pq.read_table(INDEX/'sampling_metadata.parquet',
                             columns=['episode_uid','t','quality','left_entity','right_entity'])
        if not all(meta[k].equals(dataset.table[k]) for k in ('episode_uid','t')):
            raise ValueError("V3.5 sampling metadata does not match the training manifest")
        self.groups = []
        self.stats = {}
        phase = cfg['interaction_phase_sampling']
        def codes(k):
            import pandas as pd
            return pd.factorize(meta[k].to_pandas(), sort=True)[0]
        pairs = 16*codes('left_entity') + codes('right_entity')
        buckets = meta['quality'].to_pandas().to_numpy()
        dataset.replay = (buckets=='Conflict') & cfg['conflict_as_replay']
        for label, key in BUCKETS.items():
            idx = np.flatnonzero(buckets == label)
            if phase['enabled'] and label in ('Core','Transition'):
                ids, counts = np.unique(pairs[idx], return_counts=True)
                probs = phase_probs(counts, phase)
                for i, p in zip(ids, probs):
                    self.groups.append((idx[pairs[idx]==i], p*cfg[key]))
                ratio = float((probs*len(idx)/counts).max())
            else:
                self.groups.append((idx, cfg[key]))
                ratio = 1.
            self.stats[label] = dict(rows=len(idx), fraction=cfg[key], max_phase_density=ratio)
        self.probs = np.array([g[1] for g in self.groups])
        if not np.isclose(self.probs.sum(), 1) or np.any(self.probs < 0):
            raise ValueError("Invalid sampling mixture")
        self.n = len(dataset)//(world*batch)*(world*batch)
        self.seed, self.rank, self.world, self.batch = seed, rank, world, batch
        self.steps = self.n//(world*batch)
        self.epoch = self.offset = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed+self.epoch)
        n = np.diff(np.rint(np.r_[0., self.probs.cumsum()]*self.n).astype(int))
        draws = []
        for (idx, _), count in zip(self.groups, n):
            # Exhaust shuffled pools before repeating any example in a stratum.
            while count > 0:
                draws.append(rng.permutation(idx)[:count])
                count -= len(idx)
        order = np.concatenate(draws)
        rng.shuffle(order)
        return iter(order[self.offset*self.world*self.batch+self.rank::self.world].tolist())

    def __len__(self):
        return self.n//self.world - self.offset*self.batch
