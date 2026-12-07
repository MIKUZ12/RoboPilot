"""Offline CF event counts from existing canonical Train states/actions and archived exposure."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

import h5py
import mujoco
import numpy as np
from wan_v2_train_geometry import INDEX

BASE=INDEX.parents[1]/'wan-robomaster-v2-spatial-afFeFhXm'


@lru_cache(maxsize=96)
def geom_owners(xml):
    model=mujoco.MjModel.from_xml_path(xml)
    return [mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(k)) or '' for k in model.geom_bodyid]


def obstacles(path, f, names):
    # Canonical traces store contact pairs at observed 20 Hz boundaries, without force.
    meta=json.loads(f.attrs['provenance'])
    try:
        owners=geom_owners(meta['xml'])
    except (ValueError, OSError) as e:
        return None,dict(episode=meta['episode'],error=str(e).splitlines()[0])
    def role(n):
        if 'gripper0' in n:return 'hand'
        if 'robot0_link' in n and 'robot0_link0' not in n:return 'arm'
        if 'robot0' in n:return 'robot'
        if any(n==x or n.startswith(x+'_') for x in names):return 'task_object'
        return 'obstacle'
    roles=np.array([role(n) for n in owners])
    pairs=f['contact_geom_pairs'][:]
    offsets=f['contact_offsets'][:]
    assert len(pairs)==offsets[-1] and (not len(pairs) or pairs.max()<len(owners)),path
    a,b=roles[pairs].T
    def hit(x,y):
        return ((x=='arm') & np.isin(y,['task_object','obstacle'])) | ((x=='hand') & (y=='obstacle'))
    flags=hit(a,b)|hit(b,a)
    return np.array([flags[i:j].any() for i,j in zip(offsets[:-1],offsets[1:],strict=True)]),None


def process(out):
    rows=json.loads(INDEX.read_text())['records']
    by_ep=defaultdict(list)
    for line in (BASE/'train_operations.jsonl').open():
        op=json.loads(line)
        if op['source']=='cf':
            by_ep[op['row']].append(op)
    exp=Counter()
    for log in sorted((BASE/'training').glob('rank_*.jsonl')):
        with log.open() as stream:
            for line in stream:
                for m in json.loads(line)['meta']:
                    if m['source']=='cf':
                        exp[m['task'],m['episode'],m['op_start'],m['t']]+=1
    windows,exposures=Counter(),Counter()
    errs={}
    for i,ops in by_ep.items():
        r=rows[i];assert r['source']=='cf'
        with h5py.File(r['path']) as f:
            assert json.loads(f.attrs['provenance'])['source']=='cf'
            xyz=f['objects'][:];hold=f['held'][:].astype(bool);close=f['actions'][:,6]>0
            offset=np.linalg.norm
            names=f['names'].asstr()[:]
            ob,err=obstacles(r['path'],f,names)
            if err:errs[i]=err
        for op in ops:
            objects=range(hold.shape[1]) if op['object_id'] is None else [op['object_id']]
            for t in op['starts']:
                ends=t+16
                s=slice(t,ends+1)
                fresh=[(j,k) for j in objects for k in range(t,ends) if not hold[k,j] and not (k and close[k-1]) and close[k]]
                grasp=any(any(hold[z:z+3,j].all() and (xyz[z:z+3,j,2]-xyz[k,j,2]>=.02).all()
                              for z in range(k+1,ends-1)) for j,k in fresh)
                carry=any(any(hold[z:z+8,j].all() and offset(xyz[z+7,j,:2]-xyz[z,j,:2])>=.02
                              for z in range(t,ends-6)) for j in objects)
                dropped=any(any(hold[z,j] and not hold[z+1:z+4,j].any() and close[z:z+3].all()
                                 and xyz[z,j,2]-xyz[z+3,j,2]>=.02 for z in range(t,ends-2)) for j in objects)
                flags={'total':True,'free_motion_label':op['operation']=='Free Motion',
                       'close_without_stable_hold':any(k+3<=ends and not any(hold[z:z+3,j].all() for z in range(k+1,ends-1)) for j,k in fresh),
                       'drop_candidate':dropped,'successful_grasp_with_2cm_lift':grasp,'stable_carry_8_frames_2cm_xy':carry,
                       'obstacle_contact_20hz':ob is not None and ob[s].any(),'known_contact_windows':ob is not None}
                slot=(r['task'],r['episode'],op['start'],t)
                multiplicity=exp.pop(slot,0)
                for label,ok in flags.items():
                    if ok:windows[label]+=1;exposures[label]+=multiplicity
    assert sum(exp.values())==0 and windows['total']==96907 and exposures['total']==240000
    result=dict(pool=dict(windows),actual_exposure=dict(exposures),geometry_map_errors=errs,
                note='Categories can overlap. Obstacle contact uses persisted 20 Hz contact geometry, with no force or 500 Hz event coverage.')
    (out/'cf_window_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ('pool','actual_exposure')}))


if __name__=='__main__':
    process(Path(sys.argv[1]))
