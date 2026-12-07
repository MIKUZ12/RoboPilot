"""Only open the full build after the expert pilot has passed end-to-end checks."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from v2_canonical_resync import VIEWS, digest, pilots, records
from wan_v2_event_contract import load_window


def main(out):
    tested=[]
    for i,row in pilots(records()):
        path=out/'pilot/expert'/f'{row["task"]}_{row["episode"]}.json'
        doc=json.loads(path.read_text())
        audit=doc['audit']
        new=doc['record']
        h5=Path(new['path'])
        assert audit['row']==i and audit['frames']==row['frames'] and audit['action_array_identical']
        assert audit['state_pose_exact_frames']==audit['frames'] and audit['transitions']==audit['frames']-1
        assert audit['recheck_frames'][0]==0 and audit['recheck_frames'][-1]==row['frames']-1
        assert audit['fk_pad_error_px_max']<1 and audit['external_camera_stable']
        assert len(audit['transition_probe'])>=2 and digest(h5)==new['sha256']
        assert all(np.isfinite(t['same_index_eef_mm']) for t in audit['transition_probe'])
        with h5py.File(h5,'r') as f:
            # A synthetic coordinate-only intent checks the actual batch reader's RGB route.
            # This intent is a preflight fixture and never becomes a data index entry.
            point=f['arm_uv'][0]
            if (point>=-32).all() and (point<=159).all():
                op=dict(start=0,end=16,path=np.repeat(point[None],32,axis=0),object=None,terminal='OPEN')
                stored=(f[VIEWS[0]][:17],f[VIEWS[1]][:17])
                command=f['actions'][:16]
                views,_,actual,_,_=load_window(new,op,0,16)
                assert all(np.array_equal(v,s) for v,s in zip(views,stored,strict=True))
                assert np.array_equal(actual,command)
        tested.append(audit)
    assert {a['task'] for a in tested}==set(range(10))
    probe=[x for r in tested for x in r['transition_probe']]
    result=dict(status='passed',tasks=len(tested),episodes=len(tested),frames=sum(a['frames'] for a in tested),
                same_index_replay_median_eef_mm=float(np.median([p['same_index_eef_mm'] for p in probe])),
                same_index_replay_max_eef_mm=max(p['same_index_eef_mm'] for p in probe),
                minus_one_replay_median_eef_mm=float(np.median([p['minus_one_action_eef_mm'] for p in probe])),
                replay_probes=len(probe),replay_exact_controller_checkpoint_available=False,
                state_action_alignment='archived state timestamps, action byte equality and canonical transition index',
                audits=tested)
    tmp=out/'pilot_complete.tmp'
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(out/'pilot_complete.json')
    print(json.dumps({k:v for k,v in result.items() if k!='audits'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    main(parser.parse_args().out)
