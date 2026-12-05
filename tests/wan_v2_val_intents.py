"""Compile the locked simulation intervention plans into fixed untimed pixel sketches."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import numpy as np
import h5py
from wan_v2_train_geometry import ROOT,xml_camera,project
from wan_v2_spatial import path_features

FROZEN=ROOT/'experiments/wan-robomaster-v0-fm-j7pJHGPN/Val-v0-frozen'


def build(out):
    manifest=FROZEN/'manifest.json'
    digest=lambda p:sha256(p.read_bytes()).hexdigest()
    assert digest(manifest)==json.loads((FROZEN/'seal.json').read_text())['sha256']
    from v05_oracle_trajectory_scheduler import stages
    pairs=[]
    for case in json.loads(manifest.read_text())['cases']:
        with h5py.File(case['hdf5']) as f:
            cam=xml_camera(f[f"data/demo_{case['demo']}"].attrs['model_file'])
        plans=[];adjustments=[]
        for branch,ref in enumerate(case['routes']):
            path=FROZEN/Path(ref['path']).name
            assert digest(path)==ref['sha256']
            with np.load(path,allow_pickle=False) as f:plans.append(dict(f))
            variant='visible_pivot' if case['task']==7 else 'visible_candidate'
            label=f"{case['kind']}_{case['task']}_{case['demo']}_{branch}"
            record=out/variant/(label+'.json')
            if record.exists():
                proof=json.loads(record.read_text());assert proof['success'] and proof['order_ok'],label
                geometry=record.with_suffix('.npy')
                plans[-1]['pad']=np.load(geometry,allow_pickle=False)
                adjustments.append(dict(strategy=variant,proof=str(record),sha256=digest(geometry),**proof))
            else:adjustments.append(None)
        branches=[]
        for i,plan in enumerate(plans):
            ops=[]
            for st in stages(plan,case,plans[1-i] if case['kind']=='path' else None):
                for typ,a,b,grip in [('Pick',st.start,st.grasp,'CLOSE'),('Place',st.grasp,st.last_interacting,'OPEN')]:
                    pixels,ok=project(plan['pad'][a:b+1],*cam)
                    assert ok.all(),(case['kind'],case['task'],case['demo'],i,typ)
                    ops.append(dict(operation=typ,object=st.name,terminal=grip,
                                    path=(127*path_features(pixels)[:,:2]).tolist()))
            branches.append(ops)
        details={}
        if case['kind']=='order':
            expected=case['expected_order']
            assert [[o['object'] for o in ops if o['operation']=='Pick'] for ops in branches]==expected
            assert expected[0]==expected[1][::-1]
        else:
            # Verify shape differences survive discarding timestamps (symmetric Hausdorff).
            a,b=[np.array(ops[1]['path']) for ops in branches]
            d=np.linalg.norm(a[:,None]-b[None,:],axis=-1)
            h=max(d.min(0).max(),d.min(1).max())
            details=dict(untimed_hausdorff_px=h,
                         prior_max_cm=100*np.linalg.norm(plans[0]['pad']-plans[1]['pad'],axis=1).max())
            assert h>1 and details['prior_max_cm']>=10
        pairs.append(dict(kind=case['kind'],task=case['task'],demo=case['demo'],horizon=case['horizon'],
                          references=[r['sha256'] for r in case['routes']],geometry_adjustments=adjustments,branches=branches,**details))
    assert len(pairs)==12
    target=out/'Val-v2-spatial.json'
    target.write_text(json.dumps(dict(seed=173,source=digest(manifest),pairs=pairs),indent=2))
    (out/'Val-v2-spatial.sha256').write_text(digest(target)+'  '+target.name+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);build(p.parse_args().out)
