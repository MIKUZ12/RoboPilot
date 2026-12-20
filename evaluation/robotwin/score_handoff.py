"""Recompute matched RoboTwin handoff outcomes. Python 3.10+, standard library."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import median

MODES = ('c2c', 'c2r')
ROUTES = ('WAM', 'KEYPOSE')
DEFAULT = Path(__file__).resolve().parent
FIELDS = ('steps', 'chunks', 'direct_chunks', 'direct_steps', 'handovers', 'returns',
          'model_calls', 'request_retries', 'wrist_flags', 'sam_fallbacks')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for buf in iter(lambda: f.read(8 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    assert rows
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.writing')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def exact(a, b):
    """Two-sided binomial test on discordant pairs."""
    n = a + b
    return min(1., (2 * sum(math.comb(n, j) for j in range(min(a, b) + 1))) / (1 << n))


def bootstrap(gaps):
    # Tasks are the sampling units. Reuse the paired differences of their 5 fixed scenes.
    rng = random.Random(42950)
    samples = sorted(100 * sum(rng.choices(gaps, k=len(gaps))) / (5 * len(gaps))
                     for _ in range(10000))
    return [round(samples[i], 2) for i in (249, 9749)]


def compare(rows):
    n = len(rows)
    pairs = Counter((int(e['old_success']), int(e['success'])) for e in rows)
    new, old = pairs[0, 1], pairs[1, 0]
    total = pairs[1, 1] + new
    old_total = pairs[1, 1] + old
    data = dict(n=n, successes=total, rate=round(100 * total / n, 2),
                old_successes=old_total, old_rate=round(100 * old_total / n, 2),
                delta_pp=round(100 * (new - old) / n, 2),
                both=pairs[1, 1], gained=new, lost=old, neither=pairs[0, 0],
                exact_p=round(exact(new, old), 8))
    for name in FIELDS:
        data[name] = sum(int(e[name]) for e in rows)
    for k in ('TIMEOUT', 'PLANNER_ERROR'):
        data[k.lower()] = sum(e['reason'] == k for e in rows)
    for tag, field in [('took_over', 'direct_chunks'), ('returned', 'returns')]:
        used = [e for e in rows if int(e[field])]
        data[tag] = len(used)
        data[tag + '_successes'] = sum(int(e['success']) for e in used)
    data['direct_last_successes'] = sum(int(e['success']) for e in rows if e['last_route'] == 'KEYPOSE')
    data['direct_last'] = sum(e['last_route'] == 'KEYPOSE' for e in rows)
    data['gained_with_takeover'] = sum(int(e['success']) == 1 and not int(e['old_success'])
                                      and int(e['direct_chunks']) > 0 for e in rows)
    data['lost_with_takeover'] = sum(not int(e['success']) and int(e['old_success']) == 1
                                    and int(e['direct_chunks']) > 0 for e in rows)
    data['median_steps'] = median(int(e['steps']) for e in rows)
    data['median_seconds'] = round(median(float(e['seconds']) for e in rows), 2)
    data['initial_rgb_exact'] = sum(int(e['initial_rgb_exact']) for e in rows)
    data['initial_rgb_max_mae'] = max(float(e['initial_rgb_max_mae']) for e in rows)
    data['initial_pose_gap_max'] = max(float(e['initial_pose_gap_max']) for e in rows)
    data['initial_camera_gap_max'] = max(float(e['initial_camera_gap_max']) for e in rows)
    data['expert_reset_max'] = max(float(e['expert_reset_max']) for e in rows)
    data['language_draw_matched'] = sum(int(e['language_draw_matched']) for e in rows)
    data['admission_rechecks'] = sum(int(e['admission_rechecks']) for e in rows)
    data['wrist_flag_episodes'] = sum(bool(int(e['wrist_flags'])) for e in rows)
    assert total + data['timeout'] + data['planner_error'] == n
    return data


def recompute(folder, cases, historical):
    protocol = json.loads((cases.parent / 'protocol.json').read_text())
    assert protocol['cases'] == digest(cases)
    specs = {e['case']: e for e in json.loads(cases.read_text())}
    old = {e['case']: e for e in read_rows(historical) if e['stage'] in MODES}
    source = read_rows(folder / 'episodes.csv')
    rows = {e['case']: e for e in source}
    decisions = read_rows(folder / 'decisions.csv')
    assert len(rows) == len(source) == len(old) == len(specs) == 500
    assert old.keys() == specs.keys() == rows.keys()
    tasks = sorted(set(e['task'] for e in source))
    assert len(tasks) == 50
    assert Counter((e['task'], e['stage']) for e in source) == {
        (t, m): 5 for t in tasks for m in MODES}
    controls = {k: [] for k in specs}
    threads = {}
    for d in decisions:
        k = d['case']
        controls[k].append(d)
        th = d['thread_digest']
        assert len(th) == 64 and threads.setdefault(th, k) == k, k
    for k, row in rows.items():
        ref, spec, seq = old[k], specs[k], controls[k]
        assert k == f"{row['stage']}/{row['task']}/seed-{row['seed']}"
        assert spec['task'] == row['task'] == ref['task']
        assert spec['mode'] == row['stage'] == ref['stage']
        assert spec['seed'] == int(row['seed']) == int(ref['seed'])
        assert spec['instruction'] == row['instruction'] == ref['instruction']
        assert spec['limit'] == int(row['step_limit']) == int(ref['step_limit'])
        assert int(row['ordinal']) == spec['ordinal']
        assert ref['success'] == row['old_success'] and int(ref['success']) in (0, 1)
        assert ref['record_sha256'] == row['old_record_sha256']
        assert int(row['success']) == int(row['reason'] == 'SUCCESS')
        n = int(row['steps'])
        assert 0 < n <= spec['limit']
        assert row['reason'] != 'TIMEOUT' or n == spec['limit']
        assert row['reason'] != 'PLANNER_ERROR' or n % 32 == 0
        assert int(row['chunks']) == len(seq) == (n + 31) // 32
        assert float(row['expert_reset_max']) <= 1.e-3
        routes = [d['route'] for d in seq]
        assert routes[0] == 'WAM' and routes[-1] == row['last_route']
        direct = 0
        for j, d in enumerate(seq):
            assert int(d['chunk']) == j and d['route'] in ROUTES
            assert int(d['first_step']) == j * 32 + 1
            assert int(d['last_step']) == min(n, j * 32 + 32)
            if d['route'] == 'KEYPOSE':
                assert not d['wam_seed'] and 1 <= int(d['waypoints']) <= 4
                direct += int(d['last_step']) - j * 32
            else:
                s = f"rt37-350-{k.split('/', 1)[1]}-{j}"
                seed = int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], 'big') % (2**31)
                assert seed == int(d['wam_seed']) and int(d['waypoints']) == 0
        assert direct == int(row['direct_steps'])
        assert routes.count('KEYPOSE') == int(row['direct_chunks'])
        pairs = list(zip(routes[:-1], routes[1:]))
        assert pairs.count(ROUTES) == int(row['handovers'])
        assert pairs.count(ROUTES[::-1]) == int(row['returns'])
        assert sum(int(d['model_calls']) for d in seq) == int(row['model_calls'])
    tab = []
    report = dict(policy='RoboPilot V3.7 + Terra, optional keyposes, no cross-episode memory',
                  checkpoint=protocol['checkpoint'], step=42950, reference='WAM + frozen per-task Skills',
                  n=len(rows), tasks=len(tasks), decisions=len(decisions), unique_threads=len(threads),
                  cases_sha256=digest(cases), formal_per_task_per_domain=5, practice=0,
                  outcome='env.eval_success', per_mode={})
    for m in MODES:
        sub = [r for r in source if r['stage'] == m]
        data = compare(sub)
        gaps = []
        for task in tasks:
            one = [r for r in sub if r['task'] == task]
            a = compare(one)
            gaps.append(a['gained'] - a['lost'])
            tab.append(dict(stage=m, task=task, **a))
        data.update(delta_task_bootstrap_95_pp=bootstrap(gaps),
                    tasks_up=sum(v > 0 for v in gaps), tasks_down=sum(v < 0 for v in gaps),
                    tasks_equal=gaps.count(0))
        report['per_mode'][m] = data
    return report, tab


def score(folder, cases, historical, create=False):
    report, tab = recompute(folder, cases, historical)
    fp = folder / 'tasks.csv'
    fs = folder / 'summary.json'
    if create:
        write_rows(fp, tab)
        report['sha256'] = {k: digest(folder / k) for k in ('episodes.csv', 'decisions.csv', 'tasks.csv')}
        fs.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    report['sha256'] = {k: digest(folder / k) for k in ('episodes.csv', 'decisions.csv', 'tasks.csv')}
    assert json.loads(fs.read_text()) == report
    assert [{k: str(v) for k, v in r.items()} for r in tab] == read_rows(fp)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    root = DEFAULT.parents[1] / 'results/v37/robotwin'
    parser.add_argument('--folder', type=Path, default=root / 'handoff')
    parser.add_argument('--cases', type=Path, default=DEFAULT / 'protocol/cases.json')
    parser.add_argument('--historical', type=Path, default=root / 'frozen/episodes.csv')
    a = parser.parse_args()
    r = score(a.folder, a.cases, a.historical)
    print('PASS', r['n'], 'episodes,', r['decisions'], 'blocks')
    for mode, stats in r['per_mode'].items():
        print(mode, stats['successes'], '/', stats['n'], 'delta (pp)', stats['delta_pp'])
