"""Offline feasibility of an agentview-visible EEF path variant; no policy or Val tuning."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from v05_oracle_trajectory_scheduler import stages
from idm_book_data import Demo
from lock_wan_robomaster_v0_val import PREVIOUS,make_env,oracle,recorded
from wan_v2_train_geometry import xml_camera, project
from wan_v2_val_intents import FROZEN


def run(job):
    case,i,out,rotate=job
    label=f"{case['kind']}_{case['task']}_{case['demo']}_{i}"
    path=Path(case['routes'][i]['path']);assert sha256(path.read_bytes()).hexdigest()==case['routes'][i]['sha256']
    with np.load(path) as f:plan=dict(f)
    demo=Demo(case['demo'],raw=case['hdf5'],load_images=False)
    env=make_env(case,cameras=False)
    try:
        if case['kind']=='order':
            origin=PREVIOUS/'order'/f"{case['task']}_{case['demo']}"/f'condition_{i}.npz'
            with np.load(origin) as f:
                assert np.array_equal(plan['pad'],f['pad'])
                plan.update({k:f[k] for k in ('rot','action','eef')})
        else:
            ref=recorded(env,demo)
            plan.update(eef=ref['eef']+(plan['pad']-ref['pad']),rot=ref['rot'],action=ref['action'])
        cam=xml_camera(demo.xml);pos,R,fovy=cam
        original=plan['pad'].copy()
        # Alternative geometric construction: pivot a held mug about its vertical
        # center, preserving the planned center of mass and the receiving plate.
        if rotate and case['task']==7:
            for stage in stages(plan,case):
                if stage.name!='white_yellow_mug_1':continue
                a,b=stage.carry,stage.last_interacting
                if b<=a:raise ValueError('no held transport interval')
                n=b-a+1
                theta=np.deg2rad(np.arange(-180,181,5))
                progress=np.linspace(0,1,n).clip(0,1)
                progress=progress**2*(3-2*progress)
                z=np.zeros((n,3));z[:,2]=1
                center=plan['object'][a:b+1]
                scores=[]
                for angle in theta:
                    rotation=Rotation.from_rotvec(z*(progress*angle)[:,None])
                    uv_yaw,_=project(center+rotation.apply(plan['pad'][a:b+1]-center),*cam)
                    excess=np.maximum(0,uv_yaw-125)+np.maximum(0,2-uv_yaw)
                    scores.append(np.square(excess).sum()+1.e-3*abs(angle))
                angle=theta[np.argmin(scores)]
                end=stage.end
                # Retreat in the new grasp orientation, then return to the original
                # wrist orientation before the next object's approach.
                tail=np.linspace(1,0,end-b+1)[1:]
                u=np.r_[progress,tail**2*(3-2*tail)]
                z=np.zeros((len(u),3));z[:,2]=angle*u
                rotation=Rotation.from_rotvec(z);sl=slice(a,end+1)
                pivot=np.concatenate((center,np.tile(center[-1],(end-b,1))))
                for key in ('eef','pad'):
                    plan[key][sl]=pivot+rotation.apply(plan[key][sl]-pivot)
                plan['rot'][sl]=(rotation*Rotation.from_rotvec(plan['rot'][sl])).as_rotvec()
        uv,ok=project(plan['pad'],*cam)
        f=64/np.tan(np.deg2rad(fovy)/2);depth=(plan['pad']-pos)@(-R[:,2])
        # C1 compression within the outer six pixels, identity throughout the interior.
        alt=uv.copy()
        for axis in (0,1):
            for edge in (-1,1):
                idx=uv[:,axis]>121 if edge==1 else uv[:,axis]<6
                d=uv[idx,axis]-121 if edge==1 else 6-uv[idx,axis]
                alt[idx,axis]=(121 if edge==1 else 6)+edge*5.9*np.tanh(d/5.9)
        delta=((alt-uv)*depth[:,None]/f)@(R[:,:2]*[1,-1]).T
        pad=plan['pad']+delta
        assert project(pad,*cam)[1].all()
        # Transform the servo reference in the same world-space displacement.
        plan.update(eef=plan['eef']+delta,pad=pad)
        result=oracle(env,demo,plan)
        observed=[name for name,t in sorted(result['onsets'].items(),key=lambda item:item[1])]
        ordered=case['kind']!='order' or observed==case['expected_order'][i]
        meta=dict(route=label,success=bool(result['success']),order_ok=ordered,observed=observed,
                  change_max_cm=float(np.linalg.norm(pad-original,axis=1).max()*100),steps=result['steps'])
        (out/(label+'.json')).write_text(json.dumps(meta))
        if result['success'] and ordered:np.save(out/(label+'.npy'),pad,allow_pickle=False)
        return meta
    finally:env.close()


if __name__=='__main__':
    root=Path(sys.argv[1]);rotate='--pivot' in sys.argv;out=root/('visible_pivot' if rotate else 'visible_candidate');out.mkdir(exist_ok=False)
    bounds=json.loads((root/'val_out_of_image.json').read_text())
    affected={(r['kind'],r['task'],r['demo'],r['branch']) for r in bounds}
    jobs=[(c,i,out,rotate) for c in json.loads((FROZEN/'manifest.json').read_text())['cases'] for i in (0,1)
          if (c['kind'],c['task'],c['demo'],i) in affected and (not rotate or c['task']==7)]
    with ProcessPoolExecutor(3,mp_context=mp.get_context('spawn')) as workers:
        for res in workers.map(run,jobs):print(json.dumps(res),flush=True)
