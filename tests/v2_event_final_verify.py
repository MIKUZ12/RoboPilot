"""Read-only seal verification for published V2-Event Train artifacts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from v2_canonical_resync import digest
from v2_event_final_build import lines
from wan_v2_event_contract import condition_path, in_bounds


def verify(out):
    m=json.loads((out/'manifest.json').read_text())
    assert all(digest(out/p)==h for p,h in m['files'].items())
    assert all(digest(p)==h for p,h in m['scripts'].items())
    assert m['optimizer_updates']==0 and not m['test_accessed'] and not m['recipe_locked']
    ops={o['id']:o for o in lines(out/'operations.jsonl')}
    npaths=0
    for p in lines(out/'paths.jsonl.gz'):
        if 'raw' not in p:
            continue
        op=ops[p['operation_id']]
        assert op['path_valid'] and in_bounds(p['raw_dense']).all()
        assert np.array_equal(p['raw']['uv'],op['path'])
        for variant in (p['raw'],*p['clean'].values(),*p['augmentation'].values()):
            xy=np.asarray(variant['uv'])
            assert xy.shape==(32,2) and in_bounds(xy).all()
            actual=condition_path(xy,spatial_samples=True)
            assert np.allclose(actual,variant['features'],atol=3e-6,rtol=0)
        for amp,variant in p['augmentation'].items():
            assert variant['endpoint_error_px']==variant['protected_error_px']==0
            assert max(variant['peak_px'],variant['model_peak_px'])<=int(amp)+1e-6
        npaths+=1
    normal=set(); tails=0
    for f in sorted(out.glob('*_index.jsonl.gz')):
        for w in lines(f):
            o=ops[w['operation_id']]
            assert w['row']==o['row'] and w['task']==o['task'] and w['source']==o['source']
            assert o['start']<=w['t']<w['t']+w['length']<=o['end']
            label=[w[k] for k in ('t','bucket','start_mask','future_mask')]
            if w['length']==16:
                assert label in o['full_windows']
            else:
                assert w['t']+w['length']==o['end'] and w['stop_event']==o['event']['event']
                assert label in o['tail_candidates'][str(w['length'])]
            if w['eligible_in_normal_candidate']:
                assert w['length']==16 and (w['row'],w['t']) not in normal
                normal.add((w['row'],w['t']))
            if w['oracle_tail_engineering_ready']:
                assert w['length'] in (4,8,12) and w['stop_event'] in (
                    'GRASP_COMPLETE','RELEASE_COMPLETE','GOAL_COMPLETE_HELD')
                tails+=1
    assert len(normal)==sum(x['windows'] for x in m['counts'].values())
    assert tails==sum(x['admitted_tails'] for x in m['counts'].values())
    with (out/'resync_77334_window_diff.csv').open(encoding='utf-8-sig') as f:
        comparison=list(csv.DictReader(f))
    assert sum(bool(x['baseline_operation']) for x in comparison)==77334
    assert all((out/x).is_file() for x in m['files'])
    print(f'Seal verified: {len(m["files"])} artifacts, {npaths} expanded paths, {len(normal)} unique complete windows, {tails} Oracle-engineered tails')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path)
    verify(p.parse_args().out)
