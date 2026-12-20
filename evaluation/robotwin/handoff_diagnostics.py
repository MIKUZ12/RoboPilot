"""Describe where matched outcomes diverged. No causal claims from self-selected interventions."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np

from rt37_jitter_eval.evidence import jaw
from score_handoff import read_rows, write_rows


def scalar(v):
    return round(float(v), 3)


def fetch(path):
    return json.loads(path.read_text())


def one(root, previous, key):
    d = root / 'episodes' / key
    before = previous / 'episodes' / key
    this, old = [fetch(t / 'episode.json') for t in (d, before)]
    assert this['case'] == old['case'] == key and this['instruction'] == old['instruction']
    assert this['step_limit'] == old['step_limit']
    assert this['checkpoint'] == old['checkpoint'] and this['chunks'][0]['route'] == 'WAM'
    with np.load(d / 'trace.npz', allow_pickle=False) as z:
        tcp, cmd, a = z['world_tcp'], z['command'], z['state']
    with np.load(before / 'trace.npz', allow_pickle=False) as z:
        past, past_cmd = z['world_tcp'], z['command']
    assert this['steps'] == len(cmd) and old['steps'] == len(past_cmd)
    old_steps, new_steps = len(past_cmd), len(cmd)
    direct = [c for c in this['chunks'] if c['route'] == 'KEYPOSE']
    first = direct[0]['start'] if direct else None
    route = [ch['route'] for ch in this['chunks']]
    stop = min(first if first else new_steps, old_steps)
    peak = np.linalg.norm(tcp[:stop+1] - past[:stop+1], axis=-1).max() * 1000
    action_equal = np.allclose(cmd[:stop], past_cmd[:stop], atol=1.e-5, rtol=0)
    result = ('both' if old['success'] else 'gained') if this['success'] else ('lost' if old['success'] else 'neither')
    event = 'no_takeover' if not direct else ('old_finished' if old_steps <= first else 'old_unfinished')
    token = this['chunks'][0]['guide']
    def signature(g):
        return {k: g.get(k) for k in ('left', 'right', 'targets', 'left_target', 'right_target')}
    old_token = old['chunks'][0]['guide']
    assert this['chunks'][0]['seed'] == old['chunks'][0]['seed']
    record = dict(case=key, stage=this['stage'], task=this['task'], outcome=result,
                  success=int(this['success']), old_success=int(old['success']),
                  steps=new_steps, old_steps=old_steps, limit=this['step_limit'],
                  first_keypose_step=first+1 if direct else None, timing=event,
                  direct_chunks=len(direct), final_route=route[-1],
                  returned=int(any(a == 'KEYPOSE' and b == 'WAM' for a, b in zip(route, route[1:]))),
                  comparison_steps=stop, max_jaw_gap_mm=scalar(peak), prefix_actions_equal=int(action_equal),
                  first_guidance_equal=int(signature(token) == signature(old_token)),
                  first_block_end_gap_mm=scalar(np.linalg.norm(tcp[min(32, stop)] - past[min(32, stop)], axis=-1).max() * 1000),
                  first_subtask=token['subtask'], old_first_subtask=old_token['subtask'],
                  first_direct_reason=direct[0]['guide']['route_reason'] if direct else '')
    # "New issue" is a visible new curve. It may be a correction or a new subtask.
    # The marker is intentionally descriptive, not an evaluation of planner intent.
    reissued = [ch for ch in this['chunks'][1:direct[0]['chunk']] if
                any(ch['guide'][arm]['update']=='issue' for arm in ('left', 'right'))] if direct else []
    cut = [ch for ch in direct if ch['direct']['schedule'][-1]['end'] > 32 or
           len(ch['direct']['schedule']) < ch['direct']['planned_steps']]
    record.update(issues_after_first_before_switch=len(reissued) if direct else None,
                  program_over_budget=len(cut),
                  first_program_over_budget=int(bool(cut) and cut[0]==direct[0]) if direct else None,
                  first_reopens_after_close=None, previous_well_tracked=None)
    if direct:
        # An observed closure is not proof of contact, nor is opening necessarily wrong.
        a0, a1 = a[first-32,[7,15]], a[first,[7,15]]
        a2 = cmd[first:direct[0]['end'],[7,15]].max(axis=0)
        record['first_reopens_after_close'] = int(np.any((a0>=.6) & (a1<=.3) & (a2>=.6)))
    requested = jaw(cmd)
    def normalized(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)
    q = normalized(cmd.reshape(-1,2,8)[:,:,3:7])
    q0 = normalized(a.reshape(-1,2,8)[:,:,3:7])
    assert np.allclose(jaw(a), tcp, rtol=0, atol=2.e-6)
    details = []
    for ch in this['chunks']:
        start, end = ch['start'], ch['end']
        shift = requested[start:end] - tcp[start]
        norms = np.linalg.norm(shift, axis=-1) * 1000
        actual = np.linalg.norm(tcp[start+1:end+1] - tcp[start], axis=-1) * 1000
        error = np.linalg.norm(requested[start:end] - tcp[start+1:end+1], axis=-1) * 1000
        if end == first:
            record['previous_well_tracked'] = int(np.any((norms.max(0)>=20) & (error.mean(0)<=10)))
        # Shortest orientation difference from the measured wrist at the block start.
        dot = np.abs(np.einsum('tij,ij->ti',q[start:end],q0[start]))
        angles = np.rad2deg(2*np.arccos(np.clip(dot,0,1)))
        for i, arm in enumerate(('left', 'right')):
            goals = cmd[start:end, 8*i+7]
            grip = np.clip(a[start:end+1, 8*i + 7], 0, 1)
            details.append(dict(case=key, stage=this['stage'], outcome=result, route=ch['route'],
                                chunk=ch['chunk'], arm=arm, first_step=start+1, last_step=end,
                                requested_mm=scalar(norms[:, i].max()), observed_mm=scalar(actual[:, i].max()),
                                requested_turn_deg=scalar(angles[:, i].max()),
                                first_direct=int(start==first),
                                mean_error_mm=scalar(error[:, i].mean()), final_error_mm=scalar(error[-1, i]),
                                grip_start=scalar(grip[0]), grip_end=scalar(grip[-1]), target_grip_end=scalar(goals[-1]),
                                closing=int(grip[0]>.6 and goals[-1]<.3),
                                opening=int(grip[0]<.3 and goals[-1]>.6)))
    record['episode_seconds'] = round(this['seconds'], 6)
    record['simulation_seconds'] = round(this['simulation_seconds'], 6)
    for b, c in zip(details[::2], this['chunks'], strict=True):
        b['planner_wall_s'] = round(c['planner_wall_s'], 6)
    for b in details[1::2]:
        b['planner_wall_s'] = None  # One planner request shared by both arms.
    return record, details


def summary(rows, blocks):
    result = {}
    for stage in ['c2c', 'c2r']:
        g = [r for r in rows if r['stage'] == stage]
        groups = {}
        for label in ['all', 'lost', 'gained', 'both', 'neither']:
            selected = [r for r in g if label == 'all' or r['outcome'] == label]
            t = [r for r in selected if r['direct_chunks']]
            previous_wins = [r for r in t if r['timing'] == 'old_finished' and r['old_success']]
            groups[label] = dict(n=len(selected), direct=len(t), returned=sum(e['returned'] for e in t),
                                 old_success_before_switch=len(previous_wins),
                                 max_pre_switch_over_20mm=sum(e['max_jaw_gap_mm'] > 20 for e in t),
                                 first_block_over_20mm=sum(e['first_block_end_gap_mm'] > 20 for e in t),
                                 median_pre_switch_max_mm=median(e['max_jaw_gap_mm'] for e in t) if t else None,
                                 equal_commands=sum(e['prefix_actions_equal'] for e in t),
                                 equal_first_guidance=sum(e['first_guidance_equal'] for e in t),
                                 median_first_step=median(e['first_keypose_step'] for e in t) if t else None,
                                 first_at_33=sum(e['first_keypose_step']==33 for e in t),
                                 first_at_65=sum(e['first_keypose_step']==65 for e in t),
                                 no_reissue=sum(not e['issues_after_first_before_switch'] for e in t),
                                 first_reopens_after_close=sum(e['first_reopens_after_close'] for e in t),
                                 first_program_over_budget=sum(e['first_program_over_budget'] for e in t),
                                 previous_well_tracked=sum(e['previous_well_tracked'] for e in t),
                                 first_by_65=sum(e['first_keypose_step'] <= 65 for e in t),
                                 direct_terminal=sum(e['final_route'] == 'KEYPOSE' for e in t))
        count = {}
        for route in ['WAM', 'KEYPOSE']:
            s = [b for b in blocks if b['stage'] == stage and b['route'] == route and b['requested_mm'] >= 20]
            count[route] = dict(n=len(s), stalled=sum(b['observed_mm'] < 5 for b in s),
                                median_tracking_mm=scalar(median(b['mean_error_mm'] for b in s)) if s else None,
                                final_error_over_20mm=sum(b['final_error_mm'] > 20 for b in s),
                                final_error_under_10mm=sum(b['final_error_mm'] < 10 for b in s))
        def by_bucket(seq):
            return dict(n=len(seq), final_error_over_20mm=sum(b['final_error_mm']>20 for b in seq),
                        median_final_error_mm=scalar(median(b['final_error_mm'] for b in seq)) if seq else None)
        for route in ['WAM', 'KEYPOSE']:
            relevant = [b for b in blocks if b['stage']==stage and b['route']==route and b['requested_mm']>=20]
            for mode, sel in [('all_blocks', relevant), ('first_direct_only', [b for b in relevant if b['first_direct']])]:
                if route == 'WAM' and mode != 'all_blocks':
                    continue
                buckets = dict()
                for size, lo, hi in [('short',20,100),('medium',100,200),('long',200,float('inf'))]:
                    ss = [b for b in sel if lo <= b['requested_mm'] < hi]
                    buckets[size] = dict(all=by_bucket(ss),
                                         low_turn=by_bucket([b for b in ss if b['requested_turn_deg']<45]),
                                         high_turn=by_bucket([b for b in ss if b['requested_turn_deg']>=45]))
                count[route][mode] = buckets
        delays = [b['planner_wall_s'] for b in blocks if b['stage']==stage and b['arm']=='left']
        runtime = dict(decisions=len(delays), planner_wall_s=sum(delays),
                       combined_episode_s=sum(e['episode_seconds'] for e in g),
                       simulation_s=sum(e['simulation_seconds'] for e in g),
                       planner_median_s=scalar(median(delays)), planner_p95_s=scalar(np.percentile(delays,95)))
        runtime['planner_share_pct'] = scalar(100 * runtime['planner_wall_s']/runtime['combined_episode_s'])
        result[stage] = dict(episodes=groups, arm_blocks_requesting_at_least_20mm=count, runtime=runtime)
    return result


def run(root, previous, folder, keys):
    pairs = [(root, previous, key) for key in keys]
    with ThreadPoolExecutor(12) as ex:
        results = list(ex.map(lambda v: one(*v), pairs))
    rows = [r for r, _ in results]
    blocks = [b for _, seq in results for b in seq]
    data = summary(rows, blocks)
    write_rows(folder / 'switch_timing.csv', rows)
    write_rows(folder / 'arm_tracking.csv', blocks)
    (folder / 'switch_summary.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    for k, z in data.items():
        print(k, {v: z['episodes'][v]['n'] for v in z['episodes']})
        print('lost', z['episodes']['lost'])
        print('gained', z['episodes']['gained'])
        print(k,'blocks', {r:x['n'] for r,x in z['arm_blocks_requesting_at_least_20mm'].items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ['root', 'previous', 'folder']:
        p.add_argument('--' + k, type=Path, required=True)
    a = p.parse_args()
    keys = [e['case'] for e in read_rows(a.folder / 'episodes.csv')]
    assert len(set(keys)) == len(keys) == 500
    run(a.root, a.previous, a.folder, keys)
