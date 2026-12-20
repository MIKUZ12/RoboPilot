"""Offline byte, shape and alignment checks. Requires numpy, no simulator."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent


def rows(name):
    with (root / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def verify():
    data = json.loads((root / 'files.json').read_text())
    for path, meta in data.items():
        f = root / path
        assert f.stat().st_size == meta['bytes']
        assert hashlib.sha256(f.read_bytes()).hexdigest() == meta['sha256']
    episodes = {e['case']: e for e in rows('episodes.csv')}
    timeline = {r['case']: r for r in rows('switch_timing.csv')}
    blocks = rows('arm_tracking.csv')
    decisions = rows('decisions.csv')
    assert set(timeline) == set(episodes)
    assert len(blocks) == len(decisions)*2 == 2*sum(int(e['chunks']) for e in episodes.values())
    by_arm = {(t['case'],int(t['chunk']),t['arm']):t for t in blocks}
    assert len(by_arm) == len(blocks)
    for b in decisions:
        for arm in ('left','right'):
            t=by_arm[b['case'],int(b['chunk']),arm]
            for k in ('route','first_step','last_step'):
                assert b[k]==t[k]
            assert abs(float(t['mean_error_mm'])-float(b[arm+'_error_mm']))<=.002
    for k,t in timeline.items():
        for field in ('old_success','success','steps','direct_chunks','stage'):
            assert t[field] == episodes[k][field]
    stats = json.loads((root / 'switch_summary.json').read_text())
    for mode in ('c2c','c2r'):
        entries = [r for r in timeline.values() if r['stage']==mode]
        for group in ('both','neither','lost','gained','all'):
            total = [r for r in entries if group=='all' or r['outcome']==group]
            direct = [e for e in total if int(e['direct_chunks'])>0]
            check = stats[mode]['episodes'][group]
            assert check['n'] == len(total) and check['direct'] == len(direct)
            assert check['first_by_65'] == sum(int(e['first_keypose_step'])<=65 for e in direct)
            assert check['no_reissue'] == sum(int(e['issues_after_first_before_switch'])==0 for e in direct)
            assert check['first_reopens_after_close'] == sum(int(e['first_reopens_after_close']) for e in direct)
        for route in ('WAM','KEYPOSE'):
            chosen = [b for b in blocks if b['stage']==mode and b['route']==route and float(b['requested_mm'])>=20]
            check=stats[mode]['arm_blocks_requesting_at_least_20mm'][route]
            assert check['n']==len(chosen) and check['final_error_over_20mm']==sum(float(b['final_error_mm'])>20 for b in chosen)
    ranges = rows('ranges.csv')
    assert len(episodes) == len(ranges) == 500
    assert set(episodes) == {e['case'] for e in ranges}
    seen = set()
    for mode in ('c2c', 'c2r'):
        file = mode + '.npz'
        with np.load(root / file, allow_pickle=False) as z:
            observed, command = z['tcp'], z['cmd_tcp']
        assert command.shape == observed.shape and command.shape[1:] == (2, 3)
        assert np.isfinite(observed).all() and np.isfinite(command).all()
        assert observed.dtype == command.dtype == np.float32
        offset = 0
        for index in ranges:
            if index['file'] != file:
                continue
            k = index['case']
            row = episodes[k]
            assert row['stage'] == mode and k not in seen
            seen.add(k)
            start, stop = int(index['start']), int(index['stop'])
            assert offset == start and stop == start + int(row['steps']) + 1
            assert int(row['steps']) == int(index['steps'])
            assert np.array_equal(command[start], observed[start])
            sl = slice(start + 1, stop)
            mm = 1000 * np.linalg.norm(observed[sl] - command[sl], axis=-1).mean(0)
            ref = [float(row[x + '_error_mm']) for x in ('left', 'right')]
            assert np.allclose(mm, ref, rtol=1.e-5, atol=.002), (k, mm, ref)
            for i in range(int(row['chunks'])):
                for a, arm in enumerate(('left','right')):
                    b=by_arm[k,i,arm]
                    first, last = start+int(b['first_step']), start+int(b['last_step'])
                    diff = np.linalg.norm(command[last,a]-observed[last,a])*1000
                    reach = np.linalg.norm(command[first:last+1,a]-observed[first-1,a], axis=1).max()*1000
                    assert abs(float(b['final_error_mm'])-diff)<.002, (k,i,arm)
                    assert abs(float(b['requested_mm'])-reach)<.002, (k,i,arm)
            offset = stop
        assert offset == len(observed)
    assert seen == set(episodes)
    print('Verified', len(data), 'files and', len(ranges), 'disjoint episode traces')


if __name__ == '__main__':
    verify()
