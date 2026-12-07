"""Exact frame and window accounting for the Phase 1 Expert rejects."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from wan_v2_train_geometry import INDEX


BASE = INDEX.parents[1] / 'v2-event-phase1-A7XBkIfD'
LIMITS = np.array([1., .35, 1., 1., 1., .02, .02])
NAMES = ('eef_mm','eef_pixel','finger_mm','external_mae','wrist_mae','external_changed','wrist_changed')
VIEWS = ('external','wrist')


def inputs():
    catalog=json.loads(INDEX.read_text())['records']
    with (BASE/'old_canonical_rejections.csv').open() as stream:
        rejected=list(csv.DictReader(stream))
    assert len(rejected)==18423 and all(r['source']=='expert' for r in rejected)
    groups=defaultdict(list)
    for r in rejected:
        idx=int(r['row'])
        assert catalog[idx]['source']=='expert'
        groups[idx].append(r)
    return catalog,groups


def quantiles(values):
    return dict(zip(('p0','p25','p50','p75','p90','p95','p99','max'),
                    map(float,np.quantile(values,[0,.25,.5,.75,.9,.95,.99,1])),strict=True)) if len(values) else {}


def main(out):
    catalog,groups=inputs()
    populations=defaultdict(list)
    episodes=defaultdict(set)
    breakdown=defaultdict(Counter)
    windows=defaultdict(Counter)
    with (out/'rejected_frame_union.csv').open('w',newline='') as handle:
        table=csv.writer(handle)
        table.writerow(['row','task','episode','frame',*NAMES,'external_fail','wrist_fail','state_fail',
                        'rejected_window_multiplicity','targets'])
        for i,r in enumerate(catalog):
            if r['source']!='expert':
                continue
            task,ep=r['task'],r['episode']
            with h5py.File(r['path'],'r') as f:
                err=f['registration_errors'][:]
                bad=~(err<=LIMITS).all(axis=1)
                assert np.array_equal(f['frame_ok'][:],~bad) and np.isfinite(err).all()
            populations['all_train'].append(err)
            included=set()
            rejected=set()
            multiplicity=Counter()
            targets=defaultdict(set)
            for w in groups[i] if i in groups else ():
                t=int(w['t'])
                actual=np.flatnonzero(bad[t:t+17])+t
                assert np.array_equal(actual,json.loads(w['violating_frames']))
                included.update(range(t,t+17))
                rejected.update(actual)
                for frame in actual:
                    multiplicity[frame]+=1
                    if w['object']:
                        targets[frame].add(w['object'])
                e=err[t:t+17]
                e_bad=(e[:,3]>1)|(e[:,5]>.02)
                w_bad=(e[:,4]>1)|(e[:,6]>.02)
                for loc in ('all',str(task)):
                    windows[loc]['windows']+=1
                    windows[loc]['external_only']+=bool(e_bad.any() and not w_bad.any())
                    windows[loc]['wrist_only']+=bool(w_bad.any() and not e_bad.any())
                    windows[loc]['both']+=bool(w_bad.any() and e_bad.any())
            if included:
                populations['covered_by_rejected_window'].append(err[sorted(included)])
            if rejected:
                populations['trigger_frames'].append(err[sorted(rejected)])
                for t in sorted(rejected):
                    row=err[t]
                    external,wrist=row[3]>1 or row[5]>.02,row[4]>1 or row[6]>.02
                    state=(row[:3]>LIMITS[:3]).any()
                    table.writerow([i,task,ep,t,*map(float,row),int(external),int(wrist),int(state),
                                    multiplicity[t],';'.join(sorted(targets[t]))])
                    if external: episodes['external'].add((task,ep))
                    if wrist: episodes['wrist'].add((task,ep))
                    if state: episodes['state'].add((task,ep))
                    episodes['all'].add((task,ep))
                    for loc in ('all',str(task)):
                        k=breakdown[loc]
                        k['unique_trigger_frames']+=1
                        k['external_only']+=bool(external and not wrist)
                        k['wrist_only']+=bool(wrist and not external)
                        k['both_views']+=bool(external and wrist)
                        k['state_failure']+=bool(state)
    distro={}
    for p,frames in populations.items():
        x=np.concatenate(frames,axis=0)
        measures={}
        for i,name in enumerate(NAMES):
            series=x[:,i]
            failed=series[series>LIMITS[i]]
            measures[name]=dict(limit=float(LIMITS[i]),all=quantiles(series),n_exceed=len(failed),
                                exceed_value=quantiles(failed),excess_over_limit=quantiles(failed-LIMITS[i]))
        distro[p]=dict(n=len(x),metrics=measures)
    by_case={k:len(v) for k,v in episodes.items()}
    per_task={str(t):{k:sum(task==t for task,_ in v) for k,v in episodes.items()} for t in range(10)}
    stats=dict(distributions=distro,windows=windows,trigger_counts=breakdown,
               unique_episodes=by_case,unique_episodes_by_task=per_task)
    (out/'archived_statistics.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(dict(frames=distro['trigger_frames']['n'],episodes=by_case,breakdown=breakdown),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
