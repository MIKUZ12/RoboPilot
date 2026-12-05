"""Current robot-only pad kinematics and Train registration; no simulator access at inference."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / 'experiments/wan-robomaster-v0-fm-j7pJHGPN/train_index.json'


def pad_positions(proprio):
    # Robot0 hand quaternion defines the orientation sensor. The Panda gripper
    # mount (-90 degrees) and finger attachment (+90 degrees) cancel in this frame.
    q = np.asarray(proprio, dtype=np.float64)
    local = np.zeros((*q.shape[:-1], 2, 3))
    local[..., 1] = q[..., 6:8] + [0.0035, -0.0035]
    local[..., 2] = 0.0524 + 0.056 - 0.015 - 0.097
    rot = Rotation.from_rotvec(q[..., 3:6].reshape(-1,3)).as_matrix().reshape(*q.shape[:-1],3,3)
    return q[..., None, :3] + local @ rot.swapaxes(-1,-2)


def project(xyz, pos, rotation, fovy):
    camera = (xyz - pos) @ (rotation * [1,-1,-1])
    depth = camera[...,2:]
    uv = 63.5 + (64/np.tan(np.deg2rad(fovy)/2))*camera[..., :2]/np.where(depth>0,depth,1)
    return uv, (depth[...,0]>0) & ((uv>=0)&(uv<=127)).all(-1)


def xml_camera(xml):
    root = ET.fromstring(xml)
    cam = root.find('worldbody/camera[@name="agentview"]')
    if cam is None:
        raise ValueError('agentview is not a fixed world camera')
    pos=np.fromstring(cam.attrib['pos'],sep=' ')
    quat=np.fromstring(cam.attrib['quat'],sep=' ')
    return pos,Rotation.from_quat(quat[[1,2,3,0]]).as_matrix(),float(cam.get('fovy',45))


def audit(out):
    rows=json.loads(INDEX.read_text())['records']
    assert Counter(r['source'] for r in rows)=={'cf':3399,'expert':442}
    stats={'train_index':str(INDEX),'index_sha256':hashlib.sha256(INDEX.read_bytes()).hexdigest()}
    with (out/'fk_by_episode.jsonl').open('x') as log:
        for source in ('cf','expert'):
            errors=[]; worst={}
            for r in (r for r in rows if r['source']==source):
                with h5py.File(r['path']) as f:
                    q=f['proprio'][:]; centers=pad_positions(q).mean(1)
                    if source=='cf':
                        cam=(f['camera_position'][0,0],f['camera_rotation'][0,0],f['camera_fovy'][0])
                        eligible=np.ones(len(q),bool)
                    else:
                        with h5py.File(r['raw']) as raw:
                            d=raw[f"data/demo_{r['episode']}"]
                            cam=xml_camera(d.attrs['model_file'])
                            assert np.array_equal(f['actions'][:],d['actions'][1:len(q)])
                        eligible=f['frame_ok'][:].astype(bool)
                    uv,_=project(centers,*cam)
                    e=np.linalg.norm(uv-f['arm_uv'][:],axis=1)
                    assert np.isfinite(e).all()
                    idx=np.flatnonzero(eligible)
                    if not len(idx):raise ValueError('admitted episode with zero registered frames')
                    t=int(idx[np.argmax(e[idx])])
                    rec=dict(source=source,task=r['task'],episode=r['episode'],valid_frames=len(idx),t=t,
                             max_px=e[t],violations=int((e[idx]>=1).sum()))
                    print(json.dumps(rec),file=log)
                    if not worst or worst['max_px']<e[t]:worst=rec
                    errors.append(e[idx])
            values=np.concatenate(errors)
            stats[source]=dict(frames=len(values),episodes=len(errors),worst=worst,median_px=float(np.median(values)),
                               p99_px=float(np.quantile(values,.99)),violations=int((values>=1).sum()))
    (out/'fk_audit.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))
    assert all(stats[s]['violations']==0 for s in ('cf','expert')), 'FK center registration >=1 px'

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('out',type=Path);audit(parser.parse_args().out)
