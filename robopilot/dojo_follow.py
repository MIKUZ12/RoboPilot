"""Offline checks of recorded policies. Observed TCP and reward diagnostics never enter the policy."""
import csv
import json
import os
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

ARMS=('left','right')

def calibration(task):
    base=Path(__file__).resolve().parents[1]/'robopilot_v3_5_data/manifests'
    ep=pq.read_table(base/'episodes.parquet',columns=['episode_path'],filters=[('task_name','=',task)])
    with h5py.File(ep['episode_path'][0].as_py(),'r') as f:
        camera=f['vision/cam_head']
        k=camera['intrinsic_matrix'][:]
        e=camera['extrinsic_matrix'][0]
        assert tuple(camera['shape'][:2])==(480,640)
        return k @ (np.diag([1,-1,-1,1]) @ np.linalg.inv(e))[:3]

def project(p,xyz):
    clip=xyz@p[:,:3].T+p[:,3]
    return clip[...,:2]/clip[...,2:3]

def observed(folder,task):
    p=calibration(task)
    samples=[]
    for f in sorted((folder/'episode_0000').glob('chunk_*_wam.json')):
        chunk=json.loads(f.read_text())
        assert chunk['observed_tcp_poses']['format']=='canonical_xyz_m_rot6d'
        xyz=np.array(chunk['observed_tcp_poses']['samples'])[...,:3]
        # Steer-S1 already applied the offset before rotating world XYZ to Y,-X,Z.
        world=xyz[...,[1,0,2]]*[-1,1,1]
        if samples:
            np.testing.assert_allclose(samples[-1][-1],world[0],atol=1e-4)
        samples.append(world[1:] if samples else world)
    return project(p,np.concatenate(samples))

def predicted(x):
    from openwam.dataloader.robodojo_contract import arx_x5_calibration
    from openwam.dataloader.utils.poses import eef20_to_arms,robot_base_to_env_relative_world
    poses=eef20_to_arms(x)
    w=[]
    for j,a in enumerate(ARMS):
        c=arx_x5_calibration()['arms'][a]
        pose=robot_base_to_env_relative_world(poses[2*j], c['base_pos_relative_to_env_origin'],c['base_quat_wxyz'])
        w.append(pose[:,:3]+Rotation.from_quat(pose[:,[4,5,6,3]]).apply([.145,0,0]))
    return np.stack(w,1)

def diagnostic(run,row):
    task=row['task']
    terra=Path(row['sim'])/'terra'
    logs=[json.loads(f.read_text()) for f in sorted(terra.glob('input_*.json'))]
    uv=observed(terra,task)
    rows=[]
    deltas=[]
    canvas=[]
    for i,log in enumerate(logs):
        first=i*32
        src=terra/f'episode_0000/codex_workspace/observations/decision_{i:04}/cam_head.jpg'
        img=cv2.imread(str(src))
        pair=terra/f'paired_{i:04}.npz'
        if pair.exists():
            with np.load(pair) as f:
                tr={k:predicted(f[k]) for k in f.files}
        for j,a in enumerate(ARMS):
            center=tuple(np.rint(uv[first,j]).astype(int))
            cv2.drawMarker(img,center,(0,255,255) if j==0 else (255,128,0),cv2.MARKER_CROSS,19,2)
            pid=log['plans'][a]
            if not pid:continue
            parts=log['segments'][j]['segments']
            xy=[(np.asarray(s['path'])+.5)*[2,480/256]-.5 for s in parts]
            for k,seg in enumerate(parts):
                cv2.polylines(img,[xy[k].round().astype('int32')],False,
                              (110,255,100) if seg['entity']=='OBJECT' else (255,255,255),2,cv2.LINE_AA)
            if pid==f'{a}_{i}' and parts[0]['entity']=='EEF':
                end=i+1
                while end<len(logs) and logs[end]['plans'][a]==pid:end+=1
                actual=uv[first:min(end*32+1,len(uv)),j]
                dist=np.linalg.norm(actual-xy[0][-1],axis=1)
                rows.append(dict(plan=pid,start=first,last=first+len(dist)-1,
                    pattern='-'.join(s['entity'] for s in parts),
                    start_error_px=np.linalg.norm(actual[0]-xy[0][0]),
                    initial_target_distance_px=dist[0],closest_px=dist.min(),end_px=dist[-1]))
            if pair.exists() and any(s['entity']=='OBJECT' for s in parts):
                q={k:v[:,j] for k,v in tr.items()}
                def diff(a,b):
                    return float(np.linalg.norm(q[a]-q[b],axis=1).mean()*1000)
                delta=q['plus']-q['minus']
                deltas.append(dict(decision=i,arm=a,plan=pid,paired_arms=sum(bool(z and any(s['entity']=='OBJECT' for s in z['segments'])) for z in log['segments']),
                    vs_empty_mm=diff('executed','empty'),vs_tcp_mm=diff('executed','tcp'),
                    plus_minus_mm=diff('plus','minus'),dx_final_mm=delta[-1,0]*1000,
                    dx_mean_mm=delta[:,0].mean()*1000,
                    dx_final_px=(project(calibration(task),q['plus'])[-1,0]-project(calibration(task),q['minus'])[-1,0])))
        if i in (0,1,2,3,5,8,11,13):
            canvas.append(cv2.resize(img,(320,240)))
    if canvas:
        while len(canvas)%4:canvas.append(np.zeros_like(canvas[0]))
        cv2.imwrite(str(run/'tcp_overlay.jpg'),np.vstack([np.hstack(canvas[k:k+4]) for k in range(0,len(canvas),4)]))
    for f,items in [('tcp_follow',rows),('paired',deltas)]:
        if not items:continue
        with (run/(f+'.csv')).open('w') as out:
            writer=csv.DictWriter(out,fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
        print(run.name,f,len(items),{k:round(float(np.median([r[k] for r in items])),2) for k in items[0] if k.endswith(('_mm','_px'))})
        if f=='paired':print('positive horizontal endpoint',sum(d['dx_final_px']>0 for d in items))

if __name__=='__main__':
    for run in map(Path,sys.argv[1:]):
        with (run/'closed.csv').open() as f:
            for row in csv.DictReader(f):
                if row.get('decisions'):diagnostic(run,row)
