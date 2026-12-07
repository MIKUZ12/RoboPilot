"""Verify a sealed V2.1 Train release without opening raw data or running models."""

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3


def sha256(path):
    sha = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def verify(root):
    root = Path(root).resolve()
    manifest = json.loads((root / 'dataset_manifest.json').read_text())
    if manifest.get('split') != 'Train':
        raise ValueError('expected a sealed Train release')
    path = root / 'operations.sqlite'
    actual = sha256(path)
    if actual != manifest['sha256']:
        raise ValueError('operations.sqlite SHA-256 differs from the manifest')

    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
        if db.execute('PRAGMA quick_check').fetchone() != ('ok',) or db.execute('PRAGMA foreign_key_check').fetchone():
            raise ValueError('SQLite integrity or foreign-key check failed')

        invalid = db.execute('''
            SELECT w.operation_id
            FROM window_span AS w
            JOIN operation AS o ON o.id = w.operation_id
            JOIN episode AS e ON e.id = w.episode_id
            WHERE w.episode_id != o.episode_id OR w.start >= w.stop
               OR o.start < 0 OR o.start >= o.end OR o.end >= e.frames
               OR w.start < o.start OR w.stop - 1 + w.length > o.end
               OR w.length NOT IN (4, 8, 12, 16)
               OR (w.length < 16 AND (w.stop != w.start + 1 OR w.start + w.length != o.end))
               OR NOT (o.path_valid OR o.subtask_valid)
            LIMIT 1
        ''').fetchone()
        if invalid:
            raise ValueError(f'window boundary or conditioning route is invalid: {invalid[0]}')

        invalid = db.execute('''
            SELECT id FROM operation
            WHERE (mode_valid AND (
                      mode IS NULL OR mode NOT IN ('MOVE_OPEN', 'GRASP', 'MOVE_CLOSED', 'RELEASE')
                      OR terminal != CASE WHEN mode IN ('GRASP', 'MOVE_CLOSED') THEN 'CLOSE' ELSE 'OPEN' END))
               OR (path_valid AND (path IS NULL OR json_array_length(path) != 32))
               OR (subtask_valid AND (subtask IS NULL OR length(trim(subtask)) = 0))
            LIMIT 1
        ''').fetchone()
        if invalid:
            raise ValueError(f'operation labels or path shape are inconsistent: {invalid[0]}')

        counts = [dict(source=src, length=n, windows=count, historical=historical)
                  for src, n, count, historical in db.execute('''
            SELECT e.source, p.length, count(*), sum(p.historical)
            FROM physical_window AS p JOIN episode AS e ON e.id = p.episode_id
            GROUP BY e.source, p.length ORDER BY e.source, p.length
        ''')]
        windows = sorted(manifest['full_physical'], key=lambda row: (row['source'], row['length']))
        if counts != windows:
            raise ValueError('physical window counts differ from the manifest')

    return dict(split='Train', sha256=actual, window_counts=counts)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('release', type=Path)
    print(json.dumps(verify(cli.parse_args().release), indent=2))
