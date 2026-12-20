"""Audit raw, terminal RoboTwin evidence. Reads no planner authentication files."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from rt37_jitter_eval.evidence import jaw
from rt37_jitter_eval.keypose import compile_program, describe, validate
from rt37_jitter_eval.steering import twin_motion
from score_handoff import digest, read_rows, score, write_rows


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def fingerprint(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()


def verify_keypose(pub, guide, ch, command):
    expected, params = compile_program(pub, guide['program'])
    assert np.allclose(command, expected, rtol=0, atol=1.e-10)
    assert fingerprint(params) == fingerprint(ch['direct'])
    all_states = np.vstack([pub['state'], command])
    poses = all_states.reshape(-1, 2, 8)
    translation = np.linalg.norm(np.diff(jaw(all_states), axis=0), axis=-1) * 1.e3
    # Keypose generation limits apply to commands, not to the simulator response.
    assert translation.max() <= 12.00001
    for i in (0, 1):
        r = Rotation.from_quat(poses[:, i, 3:7][:, [1, 2, 3, 0]])
        assert np.rad2deg((r[1:] * r[:-1].inv()).magnitude()).max() <= 5.00001
    opening = np.vstack([np.clip(poses[0, :, 7], 0, 1), poses[1:, :, 7]])
    assert np.abs(np.diff(opening, axis=0)).max() <= .100001


def compare_initial(first, previous):
    with np.load(previous, allow_pickle=False) as past:
        assert first['images'].shape == past['images'].shape == (3, 240, 320, 3)
        e = np.abs(first['images'].astype(float) - past['images'])
        return dict(initial_rgb_exact=int(not e.any()),
                    initial_rgb_max_mae=round(float(e.mean((1, 2, 3)).max()), 7),
                    initial_pose_gap_max=float(np.abs(first['state'] - past['state']).max()),
                    initial_camera_gap_max=max(float(np.abs(first[k] - past[k]).max()) for k in ('E', 'K')))


def scalar(v):
    return round(float(v), 3)


def audit_one(root, previous, protocol, spec, hist):
    k = spec['case']
    m, task, seed = k.split('/')
    out = root / 'episodes' / k
    log = load(out / 'episode.json')
    signed = load(out / 'receipt.json')
    result = load(root / 'receipts' / k / 'result.json')
    adm = load(root / 'leases' / k / 'expert.json')
    for record in (log, signed, result, adm):
        assert all(record[a] == spec[a] for a in ('mode', 'task', 'seed', 'case'))
    assert not {'previous_score', 'skill', 'version'} & signed.keys()
    assert adm['eligible'] and adm['plan_success']
    assert all(adm[a] == spec[a] for a in spec)
    assert adm['config'] == log['config'] == ('demo_clean' if m == 'c2c' else 'demo_randomized')
    assert m == 'c2c' or adm['clutter_match']
    assert log['scene_max_diff'] == adm['reset_max_abs'] <= .001
    assert signed['checkpoint'] == log['checkpoint'] == protocol['checkpoint']
    assert log['instruction_type'] == 'unseen'
    assert log['instruction'] == spec['instruction'] == hist['instruction']
    assert signed['instruction_sha'] == hashlib.sha256(log['instruction'].encode()).hexdigest()
    assert log['step_limit'] == spec['limit'] == int(hist['step_limit'])
    assert digest(previous / 'episodes' / k / 'episode.json') == hist['record_sha256']
    assert result['record_sha'] == digest(out / 'episode.json')
    assert result['movie_sha'] == log['movie_sha256'] == digest(out / 'replay.mp4')
    assert (out / 'terminal.jpg').stat().st_size > 100
    n = log['steps']
    reason = log['termination']
    assert result['steps'] == n and 0 < n <= spec['limit'] and n + 10 == log['frames']
    assert result['termination'] == reason and reason in ('SUCCESS', 'TIMEOUT', 'PLANNER_ERROR')
    assert log['success'] == (reason == 'SUCCESS') == (result['score'] == 1)
    assert reason != 'TIMEOUT' or n == spec['limit']
    assert reason != 'PLANNER_ERROR' or n % 32 == 0
    count = len(log['chunks'])
    assert count == result['chunks'] == log['n_chunks'] == math.ceil(n / 32)
    assert len(list((out / 'plans').glob('*.npz'))) == count
    failed_prechecks = list((root / 'audit' / 'pre_action' / k).glob('rthybrid-*.json'))
    failed_prechecks += list((root / 'audit' / 'pre_action' / k).glob('rthybrid-*/precheck-*.json'))
    for file in failed_prechecks:
        failure = load(file)
        assert failure['case'] == k and failure['policy_calls'] == 0
        assert failure['eligible'] is False and failure['scored'] is False
        if file.name.startswith('precheck-'):
            assert max(failure['compare']['frame_max']) == 0 and failure['reset_difference'] <= .001
    with np.load(out / 'trace.npz', allow_pickle=False) as a:
        poses, tcp, control, issued, xy = (a[x] for x in ('state', 'world_tcp', 'command', 'issued', 'head_xy'))
    assert poses.shape == (n + 1, 16) and tcp.shape == (n + 1, 2, 3) and control.shape == (n, 16)
    assert xy.shape == (n + 1, 2, 2)
    assert np.isfinite(control).all() and np.isfinite(poses).all()
    assert np.array_equal(issued, np.arange(n) // 32)
    assert np.allclose(tcp, jaw(poses), atol=1.e-5)
    travel = np.linalg.norm(np.diff(tcp, axis=0), axis=-1).sum(axis=0) * 1000
    follow = np.linalg.norm(jaw(control) - tcp[1:], axis=-1) * 1000
    rows = []
    for j, ch in enumerate(log['chunks']):
        base = out / 'plans' / f'{j:03d}'
        record = load(base.with_suffix('.json'))
        req, ans = record['request'], record['answer']
        guide, meta = ans['guide'], ans['meta']
        host = load(base.with_suffix('.host.json'))
        assert host['answer'] == ans and host['receipt_sha'] == fingerprint(req['receipt'])
        assert host['sha256'] == req['sha256'] == meta['sha256'] == digest(base.with_suffix('.jpg'))
        assert req['case'] == ans['case'] == k and req['chunk'] == j == ans['chunk'] == ch['chunk']
        assert meta == ch['planner'] and guide == ch['guide']
        assert not {'version', 'previous_score', 'skills_digest', 'review'} & meta.keys()
        assert meta['model'] == protocol['model'] and meta['effort'] == protocol['effort']
        assert meta['attempt'] == len(meta['errors']) + 1 and meta['thread']
        assert {x: y for x, y in ch.items() if x not in ('start', 'end')} == load(base.with_suffix('.issued.json'))
        a, b = 32 * j, min(32 * j + 32, n)
        assert a == ch['start'] and b == ch['end']
        feedback = req['receipt']
        assert set(feedback) <= set(('jaws last_executed grippers active executed_steps step_limit '
                                     'previous_route previous_subtask last_chunk_jaw_displacement_cm').split())
        assert feedback['executed_steps'] == a and feedback['step_limit'] == log['step_limit']
        prev = log['chunks'][j - 1] if j else None
        if prev:
            assert prev['route'] == feedback['previous_route']
            assert prev['guide']['subtask'] == feedback['previous_subtask']
            measured = twin_motion(poses[a-32:a+1], control[a-32:a], prev, xy[a-32:a+1])
            assert feedback['last_executed'] == measured
        else:
            assert feedback['last_executed'] is None and ch['route'] == 'WAM'
        direct = ch['route'] == 'KEYPOSE'
        assert ch['route'] == guide['route']
        with np.load(base.with_suffix('.npz'), allow_pickle=False) as z:
            assert np.array_equal(z['state'], poses[a])
            assert z['images'].shape == (3, 240, 320, 3)
            command = z['command']
            assert command.shape == (32, 16) and np.array_equal(command[:b-a], control[a:b])
            pub = {x: z[x] for x in ('K', 'E', 'state')}
            validate(guide, j, feedback, pub)
            assert feedback['jaws'] == describe(pub)
            if j == 0:
                comp = compare_initial(z, previous / 'episodes' / k / 'plans/000.npz')
            if direct:
                assert z['action'].shape == (0, 0) and 'entity_plans' not in z
                assert ch['seed'] is None and ch['wam_s'] == 0
                verify_keypose(pub, guide, ch, command)
            else:
                assert ch['direct'] is None and ch['route'] == 'WAM'
                assert z['action'].shape == (32, 80) and np.isfinite(z['action']).all()
                assert z['entity_plans'].shape[2:] == (48, 40)
                assert not z['entity_plans'][:, :, 32:].any()
                if prev and prev['route'] == 'KEYPOSE':
                    assert all(guide[arm]['update'] != 'keep' for arm in ('left', 'right'))
                    assert not any(arm['entities'] for arm in feedback['active'].values())
        progress = np.linalg.norm(tcp[b] - tcp[a], axis=-1) * 1000
        err = follow[a:b].mean(axis=0)
        rows.append(dict(case=k, chunk=j, first_step=a+1, last_step=b, route=ch['route'],
                         subtask=guide['subtask'], route_reason=guide['route_reason'],
                         wam_seed=ch['seed'], waypoints=len(guide['program']),
                         left_net_mm=scalar(progress[0]), right_net_mm=scalar(progress[1]),
                         left_error_mm=scalar(err[0]), right_error_mm=scalar(err[1]),
                         left_open_end=scalar(poses[b, 7]), right_open_end=scalar(poses[b, 15]),
                         mask_fallbacks=len(ch['fallbacks']), request_attempts=meta['attempt'],
                         model_calls=meta['model_calls'], thread_digest=fingerprint(meta['thread']),
                         guide_sha256=fingerprint(guide), observation_sha256=meta['sha256'],
                         control_s=scalar(ch['control_s']), wam_s=scalar(ch['wam_s']),
                         planner_wall_s=scalar(ch['planner_wall_s'])))
    if reason == 'PLANNER_ERROR':
        denied = load(out / 'plans' / f'{count:03d}.json')
        assert denied['answer']['guide'] is None and denied['answer']['case'] == k
        assert denied['answer']['meta']['attempt'] >= 5
        assert denied['request']['receipt']['executed_steps'] == n
    routes = [r['route'] for r in rows]
    switches = list(zip(routes, routes[1:]))
    direct_steps = sum(d['last_step'] - d['first_step'] + 1 for d in rows if d['route'] == 'KEYPOSE')
    assert routes.count('KEYPOSE') == result['direct_chunks']
    episode = dict(case=k, stage=m, task=task, seed=spec['seed'], ordinal=spec['ordinal'],
                   success=int(log['success']), reason=reason, old_success=hist['success'],
                   old_reason=hist['reason'], step_limit=spec['limit'], steps=n, chunks=count,
                   direct_chunks=routes.count('KEYPOSE'), direct_steps=direct_steps,
                   handovers=switches.count(('WAM', 'KEYPOSE')), returns=switches.count(('KEYPOSE', 'WAM')),
                   first_direct_step=routes.index('KEYPOSE') * 32 + 1 if 'KEYPOSE' in routes else None,
                   last_route=routes[-1], old_steps=hist['steps'], seconds=scalar(log['seconds']),
                   simulation_s=scalar(log['simulation_seconds']),
                   planner_wall_s=scalar(sum(ch['planner_wall_s'] for ch in log['chunks'])),
                   wam_s=scalar(sum(ch['wam_s'] for ch in log['chunks'])),
                   peak_wam_gib=scalar(max(ch['peak_GiB'] for ch in log['chunks'])),
                   left_travel_mm=scalar(travel[0]), right_travel_mm=scalar(travel[1]),
                   left_error_mm=scalar(follow[:, 0].mean()), right_error_mm=scalar(follow[:, 1].mean()),
                   model_calls=sum(r['model_calls'] for r in rows),
                   request_retries=sum(r['request_attempts'] - 1 for r in rows),
                   sam_fallbacks=sum(r['mask_fallbacks'] for r in rows),
                   wrist_flags=len(log['wrist_events']), admission_rechecks=len(failed_prechecks),
                   language_draw_matched=int(adm['language_draw_matched']),
                   expert_reset_max=adm['reset_max_abs'], **comp, instruction=spec['instruction'],
                   record_sha256=result['record_sha'], old_record_sha256=hist['record_sha256'],
                   movie_sha256=result['movie_sha'], trace_sha256=digest(out / 'trace.npz'))
    return episode, rows


def run(root, previous, folder, db, workers):
    if not __debug__:
        raise ValueError('Run without python -O to preserve audit assertions')
    cases = root / 'protocol/cases.json'
    protocol = load(root / 'protocol/protocol.json')
    assert digest(root / 'protocol/rules.json') == protocol['static_checker']
    assert digest(cases) == protocol['cases']
    assert protocol['practice'] == protocol['retry_episodes'] == 0 and not protocol['cross_episode_memory']
    items = {e['case']: e for e in load(cases)}
    assert len(items) == protocol['formal'] == 500
    for type_, suffix in [('episodes', 'episode.json'), ('receipts', 'result.json'), ('leases', 'expert.json')]:
        recorded = {p.parent.relative_to(root / type_).as_posix()
                    for p in (root / type_).glob('*/*/*/' + suffix)}
        assert recorded == items.keys(), (type_, len(recorded), sorted(items.keys() - recorded)[:4])
    assert not list((root / 'leases').glob('*/*/*/eligibility_failure.json'))
    if db:
        with sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True) as conn:
            rows = conn.execute("SELECT id, status, started, finished FROM cases").fetchall()
            assert {k for k, status, a, b in rows if status == 'done' and b >= a} == items.keys()
            assert len(rows) == len(items)
    history = previous / 'reports/episodes.csv'
    old = {r['case']: r for r in read_rows(history) if r['stage'] in ('c2c', 'c2r')}
    assert old.keys() == items.keys()
    results, errors = {}, []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(audit_one, root, previous, protocol, spec, old[k]): k
                   for k, spec in items.items()}
        for f in as_completed(futures):
            k = futures[f]
            try:
                results[k] = f.result()
            except Exception:
                errors.append((k, traceback.format_exc()))
    if errors:
        for k, msg in errors[:6]:
            print(k, msg)
        raise ValueError(f'{len(errors)} episode audit failures')
    write_rows(folder / 'episodes.csv', [results[k][0] for k in sorted(items)])
    write_rows(folder / 'decisions.csv', [d for k in sorted(items) for d in results[k][1]])
    summary = score(folder, cases, history, create=True)
    print('VERIFIED', summary['n'], 'cases,', summary['decisions'], 'blocks')
    for m, a in summary['per_mode'].items():
        print(m, a['successes'], '/', a['n'], 'took over', a['took_over'], 'returned', a['returned'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--previous', required=True, type=Path)
    p.add_argument('--folder', required=True, type=Path)
    p.add_argument('--db', type=Path, help='Optional read-only coordinator database')
    p.add_argument('--workers', default=12, type=int)
    a = p.parse_args()
    run(a.root, a.previous, a.folder, a.db, a.workers)
