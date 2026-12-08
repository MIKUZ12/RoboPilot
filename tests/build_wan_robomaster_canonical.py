"""Versioned Train-only canonical forks and registered expert geometry."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
import multiprocessing as mp
import os
from pathlib import Path

import h5py
import numpy as np

from idm_book_data import Demo, ROOT, VIEWS, write_json
from idm_book_sim import local_model, state8
from pilot_wan_robomaster_rebuild import (CAMERAS, PHASES, control_state, digest, initialize_cf, physics,
    set_control_state, set_physics, stages, synchronize, target_window)
from probe_wan_robomaster_replay import project, read_member, render
from vta_cf_ablation_data import verify_split
from vta_tracks_data import Tracks
from wan_robomaster_geometry import Geometry, scene


VERSION='libero10-train-canonical-fork-v1'
REGISTRATION=dict(eef_mm=1.,eef_px=.35,finger_mm=1.,rgb_mae_255=1.,pixels_delta_gt_12=.02)
PAIR_GATE=dict(eef_m=.035,rendered_condition_px=6.)


def encode_state(hasher, value):
    if value is None:
        hasher.update(b'none\0')
    elif isinstance(value,dict):
        for key,entry in sorted(value.items()):
            hasher.update(key.encode()+b'\0')
            encode_state(hasher,entry)
    else:
        arr=np.asarray(value)
        assert arr.dtype.kind in 'buif',arr.dtype
        hasher.update(str((arr.dtype.str,arr.shape)).encode())
        hasher.update(arr.tobytes())


class Fork:
    def __init__(self,env,archived_boundary):
        initialize_cf(env,archived_boundary)
        self.env=env
        self.state=physics(env)
        self.ctrl=control_state(env)
        self.visual=env.sim.model.site_rgba.copy()
        robot=env.robots[0]
        self.recent={k:deepcopy(v) for k,v in vars(robot).items() if k.startswith('recent_')}
        self.xml=env.env.model.get_xml()
        self.xml_sha=sha256(self.xml.encode()).hexdigest()
        self.geom=Geometry(env)
        self.images=[render(env,c) for c in CAMERAS]
        self.mask=self.geom.read()[2]
        self.hash=self.fingerprint()

    def fingerprint(self):
        hasher=sha256(self.xml_sha.encode())
        encode_state(hasher,physics(self.env))
        encode_state(hasher,control_state(self.env))
        encode_state(hasher,self.env.sim.model.site_rgba)
        return hasher.hexdigest()

    def restore(self):
        env=self.env
        set_physics(env,self.state)
        set_control_state(env,self.ctrl)
        env.sim.model.site_rgba[:]=self.visual
        for k,v in self.recent.items():
            setattr(env.robots[0],k,deepcopy(v))
        obs=env.env._get_observations(force_update=True)
        assert self.fingerprint()==self.hash,'Non-identical controller or integration state'
        assert np.array_equal(self.geom.read()[2],self.mask)
        images=[render(env,c) for c in CAMERAS]
        assert all(np.array_equal(a,b) for a,b in zip(images,self.images,strict=True)),('fork RGB',self.hash,
            [int(np.any(a!=b,axis=-1).sum()) for a,b in zip(images,self.images,strict=True)])
        return obs


def pack_geometry(rows, geom):
    arm,obj,masks,touch,held=map(np.asarray,zip(*rows,strict=True))
    return dict(arm_xyz=arm,objects=obj,mask_bits=masks,touched=touch,held=held,
                phase=stages(touch,held,obj),arm_uv=project(arm,geom.calibration),
                obj_uv=project(obj,geom.calibration),names=np.asarray(geom.names,dtype='S'))


def capture(fork,actions):
    env=fork.env
    obs=fork.restore()
    q=[]
    states=[]
    geometry=[]
    camera=[]
    visual=[]
    controller=[]
    contacts=[]
    images=[[],[]]
    model=env.sim.model
    camids=[model.camera_name2id(c) for c in CAMERAS]
    for t in range(len(actions)+1):
        states.append(physics(env))
        q.append(state8(obs))
        geometry.append(fork.geom.read())
        sim=env.sim.data
        camera.append((sim.cam_xpos[camids].copy(),sim.cam_xmat[camids].reshape(2,3,3).copy()))
        visual.append(model.site_rgba.copy())
        ctl=control_state(env)
        controller.append(ctl)
        contacts.append([(int(c.geom1),int(c.geom2)) for c in sim.contact[:sim.ncon]])
        for stream,key in zip(images,CAMERAS,strict=True):
            stream.append(render(env,key))
        if t<len(actions):
            env.step(actions[t])
            obs=synchronize(env)
    geometry=pack_geometry(geometry,fork.geom)
    cam_pos,cam_rot=map(np.asarray,zip(*camera,strict=True))
    result=dict(**geometry,sim_integration_state=np.asarray(states),proprio=np.asarray(q),actions=actions,
                camera_position=cam_pos,camera_rotation=cam_rot,camera_fovy=model.cam_fovy[camids],site_rgba=np.asarray(visual),
                frame_index=np.arange(len(q)),timestamp=np.arange(len(q))/20.,
                timestep=np.asarray([a['timestep'] for a in controller]),cur_time=np.asarray([a['cur_time'] for a in controller]),
                grip_servo_target=np.asarray([np.pad(a['gripper'],(0,2-len(a['gripper']))) for a in controller]),
                grip_servo_size=np.asarray([len(a['gripper']) for a in controller]),
                contact_offsets=np.r_[0,np.cumsum([len(rows) for rows in contacts])],
                contact_geom_pairs=np.asarray([pair for rows in contacts for pair in rows],dtype=np.int32).reshape(-1,2),
                **{f'osc_{k}':np.stack([a['ctrl'][k] for a in controller]) for k in controller[0]['ctrl']
                   if all(a['ctrl'][k] is not None for a in controller)},
                **dict(zip(VIEWS,map(np.asarray,images),strict=True)))
    assert all(np.isfinite(result[k]).all() for k in ('sim_integration_state','arm_xyz','objects','arm_uv','obj_uv','actions'))
    return result


def verify_render(env,geom,data):
    indices=(0,16,48,96,128)
    for t in indices:
        set_physics(env,data['sim_integration_state'][t])
        env.sim.model.site_rgba[:]=data['site_rgba'][t]
        arm,obj,mask,*_=geom.read()
        assert np.array_equal(mask,data['mask_bits'][t]),('segmentation',t)
        assert np.allclose(arm,data['arm_xyz'][t],rtol=0.,atol=1e-8)
        assert np.allclose(obj,data['objects'][t],rtol=0.,atol=1e-8)
        assert all(np.array_equal(render(env,c),data[k][t]) for k,c in zip(VIEWS,CAMERAS,strict=True)),('RGB',t)
    return len(indices)


def save_h5(path,arrays,metadata):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    try:
        with h5py.File(tmp,'w') as out:
            out.attrs['provenance']=json.dumps(metadata,sort_keys=True)
            for k,v in arrays.items():
                kwargs=dict(chunks=(min(4,len(v)),*v.shape[1:]),compression='lzf') if k in (*VIEWS,'mask_bits') else {}
                out.create_dataset(k,data=v,**kwargs)
        os.link(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)
    return digest(path)


def stage_counts(phases):
    # Single mutually exclusive motion phase per physical frame. An active
    # target wins over another object's approach or released state.
    p=np.where((phases==2).any(1),2,np.where((phases==1).any(1),1,np.where((phases==3).any(1),3,0)))
    return {name:int(np.count_nonzero(p==i)) for i,name in enumerate(PHASES)}


def conditioning_path(data):
    arm=data['arm_uv'][:17]
    masks=data['mask_bits'][0]
    names=[n.decode() for n in data['names']]
    k=target_window(data['phase'],0,names)
    if k<0:
        return arm.copy(),np.ones(17,dtype=bool)
    interacting=data['phase'][:17,k]==2
    obj=data['obj_uv'][:17,k]
    return np.where(interacting[:,None],obj,arm),np.where(interacting,masks[k+1].any(),True)


def pair_rows(task,ctx,branches):
    results=[]
    for (a,da),(b,db) in combinations(branches,2):
        first=('sim_integration_state','proprio','mask_bits',*VIEWS,'camera_position','camera_rotation',
               'timestep','cur_time','grip_servo_target','grip_servo_size','site_rgba',*(k for k in da if k.startswith('osc_')))
        same=a['fork_hash']==b['fork_hash'] and all(np.array_equal(da[k][0],db[k][0]) for k in first)
        xyz=np.linalg.norm(da['arm_xyz'][1:17]-db['arm_xyz'][1:17],axis=1)
        pa,aa=conditioning_path(da);pb,ab=conditioning_path(db)
        uv=np.linalg.norm(pa-pb,axis=1)
        j=(2<=pa).all(1)&(pa<=125).all(1)&(2<=pb).all(1)&(pb<=125).all(1)&aa&ab
        uv_peak=float(uv[1:][j[1:]].max(initial=0.))
        valid=bool(same and xyz.max()>=PAIR_GATE['eef_m'] and uv_peak>=PAIR_GATE['rendered_condition_px'])
        results.append(dict(task=task,context=ctx['context_id'],parent=ctx['parent_id'],start=0,
                            branches=[a['episode'],b['episode']],fork_hash=a['fork_hash'],same_initial=bool(same),
                            valid_pair=valid,eef_peak_m=float(xyz.max()),eef_last_m=float(xyz[-1]),
                            condition_peak_px=uv_peak,eef_last_px=float(np.linalg.norm(da['arm_uv'][16]-db['arm_uv'][16]))))
    return results


def build_forks(root,path,cf,groups,pilot):
    env=scene(path)
    forks=[]
    try:
        for rows,context in groups:
            ctx=context['context_id'];task=context['task_id']
            boundary,=read_member(cf,context,('simulator_state',))
            fork=Fork(env,boundary)
            xml=root/'models'/f'{fork.xml_sha}.xml'
            xml.parent.mkdir(parents=True,exist_ok=True)
            try:
                with xml.open('x') as output:output.write(fork.xml)
            except FileExistsError:
                pass
            branches=[]; faults=[]
            for row in rows:
                ep=row['sample_id']
                try:
                    actions,=read_member(cf,row,('future_actions',))
                    assert actions.shape==(128,7)
                    data=capture(fork,actions)
                    checks=verify_render(env,fork.geom,data)
                    r=dict(source='cf',task=task,episode=ep,frames=129,fork_hash=fork.hash,xml=str(xml),
                           xml_sha256=fork.xml_sha,context=context,branch=row,stage_counts=stage_counts(data['phase']),
                           rerender_exact_frames=checks,max_lift_m=float(np.maximum(data['objects'][:,:,2]-data['objects'][0,:,2],0).max()),
                           has_grasp=bool(data['held'].any()),has_release=bool(np.any(data['held'][:-1]&~data['held'][1:])))
                    branches.append((r,data))
                except (AssertionError,ValueError,RuntimeError) as error:
                    faults.append(dict(task=task,episode=ep,error=str(error)))
            repeat=None
            if pilot and branches:
                a,da=branches[0]
                check=capture(fork,da['actions'][:16])
                repeat=all(np.array_equal(da[k][:17],check[k]) for k in (*VIEWS,'mask_bits','sim_integration_state','proprio'))
                if not repeat:
                    raise RuntimeError(f'Canonical state failed deterministic repeat for context {ctx}')
            pairs=pair_rows(task,context,branches)
            for r,data in branches:
                dst=root/'cf'/f"{r['episode']}.h5"
                if dst.is_file():
                    with h5py.File(dst,'r') as existing:
                        old=json.loads(existing.attrs['provenance'])
                        assert old['fork_hash']==r['fork_hash'] and old['branch']==r['branch']
                    file_hash=digest(dst)
                else:
                    file_hash=save_h5(dst,data,r)
                r.update(path=str(dst),sha256=file_hash)
            forks.append(dict(context=context,fork_hash=fork.hash,branches=[r for r,_ in branches],faults=faults,
                              pairs=pairs,repeat_first_16_exact=repeat))
    finally:
        env.close()
    return forks


def build_experts(root,raw,task,episodes):
    env=scene(raw)
    answer=[]
    try:
        for ep in episodes:
            path=root/'expert'/f'{task}_{ep}.h5'
            if path.is_file():
                with h5py.File(path) as f:r=json.loads(f.attrs['provenance'])
                answer.append(dict(**r,path=str(path),sha256=digest(path)))
                continue
            demo=Demo(ep,raw=raw)
            env.reset_from_xml_string(local_model(demo.xml))
            env.sim.reset()
            env.set_init_state(demo.states[0])
            geom=Geometry(env)
            n=min(demo.length,len(demo.states)-1)
            rows=[]; errors=[]
            for t in range(n):
                env.sim.set_state_from_flattened(demo.states[t+1])
                obs=synchronize(env)
                rows.append(geom.read())
                current=state8(obs)
                reference=demo.proprio[t]
                rgb=[np.abs(render(env,cam).astype(np.int16)-demo.images[k][t,::-1].astype(np.int16))
                     for k,cam in zip(VIEWS,CAMERAS,strict=True)]
                errors.append([1000*np.linalg.norm(current[:3]-reference[:3]),
                               np.linalg.norm(project(current[:3],geom.calibration)-project(reference[:3],geom.calibration)),
                               1000*np.abs(current[6:]-reference[6:]).max(),
                               *[x.mean() for x in rgb],*[np.mean(x.max(-1)>12) for x in rgb]])
            error=np.asarray(errors)
            limits=np.asarray([REGISTRATION['eef_mm'],REGISTRATION['eef_px'],REGISTRATION['finger_mm'],
                               *[REGISTRATION['rgb_mae_255']]*2,*[REGISTRATION['pixels_delta_gt_12']]*2])
            frame_ok=(error<=limits).all(1)
            valid=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(frame_ok,17).all(1)) if n>=17 else np.array([],dtype=np.int64)
            data=pack_geometry(rows,geom)
            r=dict(source='expert',task=task,episode=ep,frames=n,raw=str(raw),state_index='t+1',
                   valid_windows=int(len(valid)),valid_frames=int(frame_ok.sum()),stage_counts=stage_counts(data['phase']),
                   registration_error_median=np.median(error,axis=0).tolist(),registration_error_max=error.max(0).tolist())
            data.update(proprio=demo.proprio[:n],actions=demo.actions[1:n],valid_window_starts=valid,
                        frame_ok=frame_ok,registration_errors=error,raw_xml_sha256=np.bytes_(sha256(demo.xml.encode()).hexdigest()))
            h=save_h5(path,data,r)
            answer.append(dict(**r,path=str(path),sha256=h))
    finally:
        env.close()
    return answer


def worker(job):
    kind,*args=job
    return kind,(build_forks(*args) if kind=='cf' else build_experts(*args))


def plan(db,root,pilot,existing):
    cf_groups=defaultdict(list)
    contexts={r['context_id']:r for r in map(json.loads,(db.cf/'contexts.jsonl').open())}
    accepted_train = ROOT/'data_provenance/b1-mixed-xhjWiqIK/manifest.json'
    if not accepted_train.is_file():
        accepted_train = ROOT/'experiments/b1-mixed-xhjWiqIK/manifest.json'
    previous=json.loads(accepted_train.read_text())['train']
    for ep in sorted(db.splits['train']['samples']):
        r=db.samples[ep]
        assert r['context_id'] in db.splits['train']['contexts']
        cf_groups[r['context_id']].append(r)
    skipped={f['context']['context_id'] for f in existing.get('forks',[])}
    experts_seen={(e['task'],e['episode']) for e in existing.get('experts',[])}
    for task,path in sorted(db.paths.items()):
        task_groups=[(v,contexts[k]) for k,v in cf_groups.items() if v[0]['task_id']==task and k not in skipped]
        task_groups.sort(key=lambda x:x[1]['context_id'])
        experts=sorted(i for t,i in db.splits['train']['experts'] if t==task and (t,i) not in experts_seen)
        if pilot:
            keys={p['context'] for p in [p for p in previous if p['task']==task][:2]}
            keys.update({1:{6237},6:{3343},9:{463}}.get(task,set()))
            keys.update(ctx['context_id'] for rows,ctx in task_groups[:1] if rows)
            task_groups=[(v,c) for v,c in task_groups if c['context_id'] in keys]
            experts=experts[:2]
        for j in range(0,len(task_groups),4):yield ('cf',root,path,db.cf,task_groups[j:j+4],pilot)
        for j in range(0,len(experts),3):yield ('expert',root,path,task,experts[j:j+3])


def summary(forks,experts):
    branches=[b for f in forks for b in f['branches']]
    failures=[b for f in forks for b in f['faults']]
    pairs=[p for f in forks for p in f['pairs']]
    kept=[p for p in pairs if p['valid_pair']]
    counts=Counter()
    by_task={task:Counter() for task in range(10)}
    for b in branches:
        counts.update(b['stage_counts'])
        by_task[b['task']].update(b['stage_counts'])
    return dict(valid_cf_branches=len(branches),failed_cf_branches=len(failures),total_cf_branches=len(branches)+len(failures),
                valid_independent_forks=len({f['fork_hash'] for f in forks if f['branches']}),
                total_fork_contexts=len(forks),eligible_independent_b1_forks=len({p['fork_hash'] for p in kept}),
                valid_pairs=len(kept),total_candidate_pairs=len(pairs),pair_initial_mismatch=sum(not p['same_initial'] for p in pairs),
                stage_counts=dict(counts),stage_fraction={k:v/max(sum(counts.values()),1) for k,v in counts.items()},
                stage_task={str(k):dict(v) for k,v in by_task.items()},
                cf_anomaly_fraction=len(failures)/max(1,len(branches)+len(failures)),
                exact_render_restore_frames=sum(b['rerender_exact_frames'] for b in branches),
                grasp_branches=sum(b['has_grasp'] for b in branches),release_branches=sum(b['has_release'] for b in branches),
                carry_branches=sum(b['has_grasp'] and b['max_lift_m']>=.04 for b in branches),
                experts_checked=len(experts),experts_admitted=sum(e['valid_windows']>0 for e in experts),
                valid_expert_windows=sum(e['valid_windows'] for e in experts))


def build(root,workers,pilot):
    db=Tracks();verify_split(db)
    earlier={} if pilot else json.loads((root/'pilot_manifest.json').read_text())
    if not pilot:assert earlier['admitted']
    forks=list(earlier.get('forks',[]));experts=list(earlier.get('experts',[]))
    try:
        jobs=list(plan(db,root,pilot,earlier))
        with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
            for kind,result in pool.map(worker,jobs):
                (forks if kind=='cf' else experts).extend(result)
    finally:
        db.close()
    results=summary(forks,experts)
    repeats=[f['repeat_first_16_exact'] for f in forks if f['repeat_first_16_exact'] is not None]
    covered={b['task'] for f in forks for b in f['branches']}
    basic=(covered==set(range(10)) and all(results['stage_counts'].get(k,0)>0 for k in PHASES)
           and all(results[k]>0 for k in ('grasp_branches','carry_branches','release_branches','valid_expert_windows'))
           and results['pair_initial_mismatch']==0 and results['eligible_independent_b1_forks']>=4
           and results['cf_anomaly_fraction']<=.02 and len(repeats)>0 and all(repeats))
    admitted=bool(basic and (pilot or (results['total_cf_branches']==3436 and results['experts_checked']==442)))
    target='pilot_manifest.json' if pilot else 'train_manifest.json'
    write_json(target,dict(version=VERSION,split='train',scope='pilot' if pilot else 'full',admitted=admitted,
         forks=forks,experts=experts,summary=results,expert_registration_limits=REGISTRATION,b1_gate=PAIR_GATE,
         alignment=dict(cf_action='obs[t] then action[t]',expert_state='states[t+1]',rgb='upright 128x128, no resize',
                        phase='episode stages per selected task goal; holds and contacting object displacement'),
         source_split=str(ROOT/'experiments/idm-asymmetric-r1/split.json')),root)
    print(target,admitted,results,flush=True)
    assert admitted,'Dataset gate failed; inspect the saved manifest.'


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--workers',type=int,default=16)
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    a.root.mkdir(parents=True,exist_ok=True)
    build(a.root.resolve(),a.workers,a.pilot)
