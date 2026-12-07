"""Seal reverse candidate pools with exact branch and physical supervision checks."""
import argparse
from collections import Counter
import json
from pathlib import Path

import h5py
import numpy as np

from v21_build_operations import digest
from wan_v2_event_contract import in_bounds


def main(out):
    raw=out/'reverse_pilot/pilot_manifest.json'
    audited=json.loads(raw.read_text())
    d6=[]; d7=[]; notes=[]
    for x in audited['attempts']:
        good=[]
        for b in x['branches']:
            ok=bool(b['quality_pass'])
            reason=[]
            if not ok:
                reason.append('did_not_pass_predeclared_pilot_checks')
            if b['operation'] is None:
                reason.append('invalid_operation_geometry')
            else:
                s,e=b['operation']
                with h5py.File(b['file']) as f:
                    assert len(f['agentview_rgb'])==len(f['eye_in_hand_rgb'])==len(f['actions'])+1==e+1
                    assert np.array_equal(f['frame_index'][:],np.arange(e+1))
                    assert f.attrs['initial_fingerprint']==x['initial_fingerprint']==b['initial_fingerprint']
                    assert f.attrs['episode_train_source']==x['episode']
                    touched=f['touched'][s:e+1]
                    if e-s<16 or not f['keypoint_valid'][s:e+1].all() or not in_bounds(f['arm_uv'][s:e+1]).all():
                        reason.append('no_complete_valid_16_step_window')
                    sign=f['actions'][s:e,6]
                    if b['mode']=='MOVE_OPEN' and (touched.any() or (sign>=0).any() or f['held'][s:e+1].any()):
                        reason.append('open_motion_with_recorded_interaction')
                    if b['mode']=='MOVE_CLOSED' and ((sign<=0).any() or not (f['held'][s:e+1].sum(1)==1).all()):
                        reason.append('closed_motion_uncertain_grip')
                    if x['kind']=='R4':
                        contacts=json.loads((Path(b['file']).parent/'forward_contacts.json').read_text())
                        if any(z['target_touch'] for z in contacts['substep'][s:e]):
                            reason.append('substep_touch_during_r4_withdrawal')
            row=dict(row=x['row'],kind=x['kind'],object=x['object'],task=x['task'],episode=x['episode'],**b)
            row['pool_eligible']=not reason
            row['reasons']=reason
            notes.append(row)
            if not reason:
                good.append(row)
                if b['sign']<0 or x['kind']=='R4':
                    d6.append(row)
        p=x.get('pair')
        if p and p['passed'] and len(good)==2:
            with h5py.File(good[0]['file']) as a,h5py.File(good[1]['file']) as b:
                for name in ('sim_integration_state','agentview_rgb','eye_in_hand_rgb','proprio','object_mask','held','current_finger_uv',
                             'camera_position','camera_rotation'):
                    ia=a[name][:] if name.startswith('camera_') else a[name][0]
                    ib=b[name][:] if name.startswith('camera_') else b[name][0]
                    assert np.array_equal(ia,ib),(x['task'],x['kind'],name)
            assert len({(r['mode'],r['object']) for r in good})==1
            d7.append(dict(row=x['row'],kind=x['kind'],task=x['task'],episode=x['episode'],
                           initial_fingerprint=x['initial_fingerprint'],branches=good,**p))
    manifest=dict(source=str(raw),source_sha256=digest(raw),split='Train',D6=d6,D7=d7,
                  audited_branches=notes,training_admission_pending=True,
                  rejected_reason_counts=dict(Counter(k for x in notes for k in x['reasons'])))
    (out/'reverse_pilot/verified_pools.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
