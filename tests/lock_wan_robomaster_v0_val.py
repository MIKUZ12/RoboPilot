"""Seal the specified Val intervention conditions before FM-only training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from diagnose_b1_place import initialize
from idm_book_data import ROOT, Demo, write_json
from idm_book_sim import ASSETS
from libero10_val_cases import make_env
from libero10_val_trace import ValContact
from probe_wan_robomaster_replay import camera, project
from wan_robomaster_v0_data import mirror, read, sha, split


PREVIOUS=ROOT/'experiments/wan-robomaster-TGyLUYAj/val_plans'
PANORAMA=ROOT/'experiments/libero10-val-panorama-Us1ULnce/panel_manifest.json'
TASKS={'order':(4,7,8),'path':(4,7,9)}


def recorded(env,demo):
    initialize(env,demo)
    trace=ValContact(env)
    names=tuple(trace.targets)
    n=min(demo.length,len(demo.states)-1)
    xyz=[];pad=[];grips=[]
    sim=env.sim
    for t in range(n):
        sim.set_state_from_flattened(demo.states[t+1]);sim.forward()
        xyz.append([trace._pose(k)[0] for k in names])
        pad.append(trace.data.geom_xpos[list(trace.pads)].mean(axis=0))
        hits={name:set() for name in names}
        for contact in trace.data.contact[:trace.data.ncon]:
            for a,b in ((contact.geom1,contact.geom2),(contact.geom2,contact.geom1)):
                if a in trace.pads:
                    for name in trace.geom_targets[b]:hits[name].add(trace.pads[a])
        grips.append([len(hits[k])==2 for k in names])
    coords=demo.proprio[:n]
    return dict(eef=coords[:,:3],rot=coords[:,3:6],pad=np.asarray(pad),xyz=np.asarray(xyz),grips=np.asarray(grips),
                action=np.concatenate((demo.actions[1:n],np.zeros((1,7))),axis=0),names=np.asarray(names))


def part(ref,start,stop,i):
    sl=slice(start,stop)
    hold=ref['grips'][sl,i]
    idx=np.flatnonzero(hold)
    phase=np.zeros(len(hold),dtype=bool)
    if len(idx):phase[idx[0]:idx[-1]+1]=True
    return dict(**{k:ref[k][sl].copy() for k in ('eef','rot','pad','action')},object=ref['xyz'][sl,i].copy(),
                phase=phase,target=np.full(len(hold),i,dtype=np.int16))


def join(parts):
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}


def tracks(ref):
    holds=[np.flatnonzero(x) for x in ref['grips'].T]
    if not all(map(len,holds)):return
    order=sorted(range(len(holds)),key=lambda i:holds[i][0])
    pieces=[];a=0
    for k,i in enumerate(order):
        if k+1<len(order):
            b=int(np.ceil((holds[i][-1]+holds[order[k+1]][0])/32)*16)
            if not holds[i][-1]+1<b<holds[order[k+1]][0]:return
        else:b=len(ref['eef'])
        pieces.append(part(ref,a,b,i));a=b
    return holds,order,pieces


def path_choices(ref):
    info=tracks(ref)
    if info is None:return
    holds,order,pieces=info
    # Warp a smooth bulge only within a held, elevated interval. Several
    # predetermined profiles are used by the physical feasibility oracle.
    i=order[0]
    indices=holds[i]
    for height in (.065,.045,.030):
        carry=indices[(ref['xyz'][indices,i,2]-ref['xyz'][0,i,2])>height]
        if len(carry)<13:continue
        lo,hi=int(carry[0])+1,int(carry[-1])-2
        if hi-lo<10 or hi>=len(pieces[0]['eef']):continue
        d=pieces[0]['pad'][hi,:2]-pieces[0]['pad'][lo,:2]
        if np.linalg.norm(d)<.025:continue
        d=np.r_[d/np.linalg.norm(d),0.]
        side=np.array([-d[1],d[0],0.])
        segment=np.arange(lo,hi+1)
        for center in (.50,.38,.62):
            f=np.linspace(0,1,len(segment))
            u=np.abs((f-center)/np.where(f<center,center,1-center))
            weight=(.5+.5*np.cos(np.pi*u))[:,None]
            for v,w in ((.054*side+[0,0,.045],-.054*side+[0,0,.005]),
                        (.055*side+[0,0,.035],-.055*side+[0,0,.035]),
                        (.06*side+[0,0,.09],-.04*side+[0,0,.04]),
                        (.045*side+[0,0,.11],-.025*side+[0,0,.02])):
                plans=[]
                for offset in (v,w):
                    current={k:x.copy() for k,x in pieces[0].items()}
                    for key in ('eef','pad','object'):current[key][segment]+=weight*offset
                    plans.append(join([current,*pieces[1:]]))
                if np.linalg.norm(plans[0]['pad'][segment]-plans[1]['pad'][segment],axis=1).max()>=.10:
                    yield plans,(lo,hi)


def oracle(env,demo,plan):
    obs=initialize(env,demo)
    trace=ValContact(env)
    rotations=Rotation.from_rotvec(plan['rot'])
    xyz=[]
    order={}
    elapsed=len(plan['eef'])+56
    for t in range(elapsed):
        j=min(t,len(rotations)-1)
        action=plan['action'][j].copy()
        action[:3]+=2.*(plan['eef'][j]-obs['robot0_eef_pos'])/.05
        action[3:6]+=(rotations[j]*Rotation.from_quat(obs['robot0_eef_quat']).inv()).as_rotvec()*2
        if t>=len(rotations)-1:action[-1]=-1.
        # Feasibility only. No model outputs are evaluated here, and this
        # controller never runs inside an official checkpoint rollout.
        obs,*_=env.step(np.clip(action,-1.,1.))
        hand=np.asarray(obs['robot0_eef_pos']).copy();xyz.append(hand)
        for name in trace.targets:
            if name not in order and np.linalg.norm(trace._pose(name)[0]-trace.initial[name][0])>=.025:
                order[name]=t+1
        if env.check_success():return dict(success=True,steps=t+1,onsets=order,eef=np.asarray(xyz))
    return dict(success=False,steps=elapsed,onsets=order,eef=np.asarray(xyz))


def load_existing(case,kind):
    paths=case['existing']
    if not paths:return
    keys=('eef','rot','pad','object','action','phase','target','names')
    branches=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as f:
            branches.append({k:f[k] for k in keys})
    if kind=='order':
        return branches,None
    d=np.linalg.norm(branches[0]['pad']-branches[1]['pad'],axis=1)
    changed=np.flatnonzero(d>1e-5)
    if not len(changed) or d.max()<.10:return
    return branches,(int(changed[0]-1),int(changed[-1]+1))


def intended(plan):
    sequence=[]
    for t in plan['target'][plan['phase']]:
        name=str(plan['names'][t])
        if name not in sequence:sequence.append(name)
    return sequence


def verify_pair(env,demo,case,kind,plans,span,has_verified_origin):
    prior=[];actual=[]
    if kind=='order' and not has_verified_origin:
        raise ValueError('New order plans require a physical oracle')
    for p in plans:
        assert 0<len(p['pad'])==len(p['object'])==len(p['phase'])
        if kind=='order':
            # These assets were retained by the old oracle only after both
            # physical rollouts passed. The new manifest seals them unchanged.
            prior.append(intended(p))
        else:
            r=oracle(env,demo,p)
            if not r['success']:return
            actual.append(r)
    if kind=='order':
        if len(prior[0])!=2 or prior[0]!=prior[1][::-1]:return
        return dict(expected_order=prior,oracle='previous successful paired servo check')
    assert span is not None
    begin,end=span
    initialize(env,demo)
    calibration=camera(env)
    xyz=np.stack([b['pad'][begin:end+1] for b in plans])
    uv=project(xyz,calibration)
    separations=np.linalg.norm(xyz[0]-xyz[1],axis=1)
    sep2=np.linalg.norm(uv[0]-uv[1],axis=1)
    if separations.max()<.1 or sep2.max()<4:return
    if not all(np.array_equal(plans[0][k][:begin],plans[1][k][:begin]) and
               np.array_equal(plans[0][k][end+1:],plans[1][k][end+1:]) for k in ('pad','object','phase','target')):return
    return dict(expected_order=None,carry_span=[begin,end],requested_max_3d_cm=100*float(separations.max()),
                requested_mean_3d_cm=100*float(separations.mean()),requested_max_2d_px=float(sep2.max()),
                oracle_steps=[r['steps'] for r in actual])


def candidate(job):
    kind,case,out=job
    if kind=='order':
        plans,span=load_existing(case,kind)
        r=verify_pair(None,None,case,kind,plans,span,True)
        if r is None:return None
    else:
        demo=Demo(case['demo'],raw=case['hdf5'],load_images=False)
        env=make_env(case,cameras=False)
        try:
            ref=recorded(env,demo)
            prior=load_existing(case,kind)
            options=path_choices(ref)
            from itertools import chain
            options=chain([prior] if prior is not None else [],options)
            r=None
            for plans,span in options:
                if 'names' not in plans[0]:
                    for p in plans:p['names']=ref['names']
                r=verify_pair(env,demo,case,kind,plans,span,False)
                if r is not None:break
            if r is None:return None
        finally:
            env.close()
    dest=out/'conditions'/kind/f"{case['task']}_{case['demo']}"
    dest.mkdir(parents=True,exist_ok=False)
    routes=[]
    for i,p in enumerate(plans):
        path=dest/f'{i}.npz'
        # Only fixed prescription arrays are visible to the checkpoint run.
        np.savez(path,**{k:p[k] for k in ('pad','object','phase','target','names')})
        routes.append(dict(path=str(path),sha256=sha(path),frames=len(p['pad'])))
    return dict(**{k:v for k,v in case.items() if k!='existing'},kind=kind,**r,routes=routes,
                horizon=max(t['frames'] for t in routes)+160)


def lock(out,workers):
    legal={tuple(x) for x in split('val')['experts']}
    raw={c['task']:mirror(c['hdf5']).resolve(strict=True) for c in read(PANORAMA)['cases']}
    plan=[]
    for kind,tasks in TASKS.items():
        for task in tasks:
            assert raw[task].is_relative_to(ROOT/'dataset/libero_10')
            bddl=ASSETS/'bddl_files/libero_10'/(raw[task].name.removesuffix('_demo.hdf5')+'.bddl')
            candidates=[]
            for t,ep in sorted(legal):
                if t!=task:continue
                path=PREVIOUS/kind/f'{task}_{ep}'
                previous=[str(path/f'condition_{i}.npz') for i in range(2)] if all((path/f'condition_{i}.npz').is_file() for i in range(2)) else []
                if kind=='order' and not previous:continue
                candidates.append(dict(task=task,demo=ep,hdf5=str(raw[task]),bddl=str(bddl),existing=previous))
            candidates.sort(key=lambda c:(not bool(c['existing']),c['demo']))
            plan.extend((kind,c,out) for c in (candidates[:2] if kind=='order' else candidates))
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
        results=list(pool.map(candidate,plan))
    selected=[];outcomes={}
    for kind,tasks in TASKS.items():
        for task in tasks:
            feasible=[r for r in results if r is not None and (r['kind'],r['task'])==(kind,task)]
            outcomes[f'{kind}-{task}']=[r['demo'] for r in feasible]
            selected.extend(feasible[:2])
    result=dict(cases=selected,prelocked_tasks=TASKS,physical_feasible=outcomes,seed=173,
                source='Existing order conditions, then fixed geometry-only trajectory perturbations pre-validated by scripted physical replay',
                selection='two per task, prefer verified historical plans then ascending ID; fixed Val membership',
                completed=len(selected)==12)
    write_json('val_lock_audit.json',result,out)
    assert result['completed'],outcomes
    write_json('val_lock.json',result,out)
    print('VAL_LOCKED',outcomes,flush=True)


def verify_order(case):
    path=PREVIOUS/'order'/f"{case['task']}_{case['demo']}"
    demo=Demo(case['demo'],raw=mirror(case['hdf5']),load_images=False)
    env=make_env({**case,'bddl':str(mirror(case['bddl']))},cameras=False)
    results=[]
    try:
        for i,route in enumerate(case['routes']):
            with np.load(path/f'condition_{i}.npz',allow_pickle=False) as past, \
                 np.load(mirror(route['path']),allow_pickle=False) as locked:
                assert all(np.array_equal(past[k],locked[k]) for k in locked.files)
                plan={k:past[k] for k in ('eef','rot','action')}
            outcome=oracle(env,demo,plan)
            results.append(dict(steps=outcome['steps'],success=outcome['success'],onsets=outcome['onsets'],
                                prescribed=case['expected_order'][i],valid_order=list(outcome['onsets'])==case['expected_order'][i]))
        return dict(task=case['task'],demo=case['demo'],routes=results)
    finally:
        env.close()


def order_audit(out,workers):
    legal={tuple(e) for e in split('val')['experts']}
    sealed=read(out/'Val-v0-frozen/manifest.json')
    cases=[c for c in sealed['cases'] if c['kind']=='order']
    assert len(cases)==6 and all((c['task'],c['demo']) in legal for c in cases)
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
        results=list(pool.map(verify_order,cases))
    valid=all(r['success'] and r['valid_order'] for pair in results for r in pair['routes'])
    write_json('val_order_physical_audit.json',dict(valid=valid,results=results),out)
    assert valid,'At least one frozen order condition failed model-free feasibility reproduction.'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--workers',type=int,default=12)
    p.add_argument('--audit-order',action='store_true')
    a=p.parse_args()
    (order_audit if a.audit_order else lock)(a.out.resolve(),a.workers)
