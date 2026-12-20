"""Save world-space commanded and measured jaw centers. No camera pixels or credentials."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rt37_jitter_eval.evidence import jaw
from score_handoff import digest, read_rows, write_rows


def package(root, folder):
    table = read_rows(folder / 'episodes.csv')
    assert len(table) == len({r['case'] for r in table}) == 500
    ranges = []
    for mode in ('c2c', 'c2r'):
        offset = 0
        values = []
        for row in table:
            if row['stage'] != mode:
                continue
            path = root / 'episodes' / row['case'] / 'trace.npz'
            assert digest(path) == row['trace_sha256']
            with np.load(path, allow_pickle=False) as src:
                tcp = src['world_tcp'].astype('f')
                cmd = jaw(src['command']).astype('f')
                n = len(cmd)
                assert n == int(row['steps']) == len(tcp) - 1
                assert np.isfinite(tcp).all() and np.isfinite(cmd).all()
                # Both arrays use a shared initial observed pose at index zero.
                values.append((tcp, np.concatenate([tcp[:1], cmd], axis=0)))
                ranges.append(dict(case=row['case'], file=mode + '.npz', start=offset,
                                   stop=offset + n + 1, steps=n))
                offset += n + 1
        name = folder / (mode + '.npz')
        assert len(values) == 250
        np.savez_compressed(name, tcp=np.concatenate([a for a, _ in values]),
                            cmd_tcp=np.concatenate([b for _, b in values]))
        with np.load(name, allow_pickle=False) as data:
            actual, commanded = data['tcp'], data['cmd_tcp']
            assert actual.shape == commanded.shape == (offset, 2, 3)
            for idx, item in enumerate([r for r in ranges if r['file'] == name.name]):
                sl = slice(item['start'], item['stop'])
                assert np.array_equal(actual[sl], values[idx][0])
                assert np.array_equal(commanded[sl], values[idx][1])
        print(mode, offset, name.stat().st_size, digest(name))
    write_rows(folder / 'ranges.csv', ranges)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--folder', type=Path, required=True)
    a = p.parse_args()
    package(a.root, a.folder)
