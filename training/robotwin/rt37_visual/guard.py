"""Optional fixed-budget, contact-aware sampler comparison for the 16-rank Clean setup."""

import hashlib
from copy import copy

import numpy as np

N = 549_760
RANKS = 16
EPOCHS = 10
BATCH = 8


def digest(a):
    return hashlib.sha256(np.asarray(a, dtype="<i4").tobytes()).hexdigest()


def table_digest(table):
    h = hashlib.sha256()
    for name in ["task_name", "episode_uid", "quality", "left_entity", "right_entity"]:
        values = table[name].to_pylist()
        if any(not isinstance(v, str) or "\n" in v for v in values):
            raise ValueError("Expected text without line breaks in " + name)
        h.update(name.encode() + b"\0")
        h.update("\n".join(values).encode() + b"\0")
    for name in [
        "t",
        "left_plan_id",
        "right_plan_id",
        "left_reference_present",
        "right_reference_present",
    ]:
        h.update(name.encode() + b"\0")
        h.update(np.asarray(table[name].to_numpy(), dtype="<i8").tobytes())
    return h.hexdigest()


RULE = "guarded245_freeze_mug"


class GuardedDraws:
    """Bind a sparse schedule to the exact Clean manifest, rank order and sample budget."""

    def __init__(self, original, dataset, schedule):
        if (
            original.world,
            original.batch,
            original.seed,
            original.n,
            original.steps,
        ) != (RANKS, BATCH, 350, N, 4295):
            raise ValueError(
                "This audit covers only the 16 x 8 Clean run, 4,295 steps with seed 350"
            )
        if len(dataset) != 549787 or dataset.preencoded or dataset.seed != 350:
            raise ValueError("Unexpected input dataset")
        with np.load(schedule, allow_pickle=False) as f:
            if str(f["rule"]) != RULE:
                raise ValueError(
                    "Expected a window schedule that preserves hanging_mug"
                )
            if table_digest(dataset.table) != str(f["table_sha256"]):
                raise ValueError("The ordered window manifest changed")
            self.replace = np.asarray(f["changes"], dtype=np.int64)
            self.hashes = f["rank_sha256"]
            self.target = str(f["target_sha256"])
        if self.hashes.shape != (EPOCHS, RANKS, 2) or self.replace.shape != (27488, 3):
            raise ValueError("Missing ranks or replacements")
        if (
            np.any(np.diff(self.replace[:, 0]) <= 0)
            or self.replace.min() < 0
            or self.replace[:, 0].max() >= N * EPOCHS
            or self.replace[:, 1:].max() >= len(dataset)
        ):
            raise ValueError("Invalid replacement table")
        self.base = original
        self.epoch, self.offset, self.rank = (
            original.epoch,
            original.offset,
            original.rank,
        )
        self.n, self.world, self.batch, self.steps = N, RANKS, BATCH, original.steps
        self.stats = dict(
            baseline=original.stats,
            recipe=RULE,
            replacements=len(self.replace),
            counts=[1346912, 3051168, 549760, 549760],
            order_sha256=self.target,
        )

    def __len__(self):
        return self.n // self.world - self.offset * self.batch

    def __iter__(self):
        if not (
            0 <= self.epoch < EPOCHS
            and 0 <= self.rank < RANKS
            and 0 <= self.offset <= self.steps
        ):
            raise ValueError("Out-of-range epoch, rank or offset")
        s = copy(self.base)
        s.epoch, s.rank, s.offset = self.epoch, self.rank, 0
        seq = np.fromiter(s, dtype=[("i", "<i4"), ("d", "<i8")])
        first = self.epoch * N + self.rank
        if not np.array_equal(seq["d"], first + np.arange(N // RANKS) * RANKS):
            raise ValueError("Native draw IDs changed")
        x = seq["i"]
        before, after = self.hashes[self.epoch, self.rank]
        if digest(x) != before:
            raise ValueError("Native sampler order changed. Keep its baseline weights.")
        changes = self.replace
        d, old, new = changes[
            (changes[:, 0] // N == self.epoch) & (changes[:, 0] % RANKS == self.rank)
        ].T
        positions = (d - first) // RANKS
        if not np.array_equal(x[positions], old):
            raise ValueError("Replacement positions do not match the native sequence")
        x[positions] = new
        if digest(x) != after:
            raise ValueError("Unexpected replacement indices")
        suffix = seq[self.offset * BATCH :]
        return zip(suffix["i"].tolist(), suffix["d"].tolist())
