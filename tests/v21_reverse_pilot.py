"""Bounded Train Expert reverse replay and exact in-run fork validation."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import time

import h5py
import imageio.v2 as imageio
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from idm_book_sim import local_model, state8
from libero10_val_trace import ValContact, COLLISION_N
from pilot_wan_robomaster_rebuild import CAMERAS, control_state, physics, set_control_state, set_physics
from v2_event_final_runtime import make_env, ResyncObservationAdapter, OracleStop
from v21_build_operations import ADMITTED, CATALOG, EVENTS, settings
from v21_pre_audit_motion import contacts, count_true
from wan_v2_event_contract import project_expanded, condition_path

TRACK=dict(lookahead=2, tail=8, reference_steps=16, translation_m=.05, rotation_rad=.5)
ROT_EPS=1e-6


def save(path, record):
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


def select_part(ids):
    best={}
    for rid in ids:
        r=CATALOG[rid]
        if r['source']!='expert': continue
        with h5py.File(r['path']) as f:
            q,a,x,xyz,held,touch,goals=(f[k][:] for k in ('proprio','actions','arm_xyz','objects','held','touched','goal_predicates'))
            names=f['names'].asstr()[:].tolist()
            contact=contacts(r,f,names)
            cam=f['camera_position'][0,0],f['camera_rotation'][0,0],f['camera_fovy'][0]
        if contact is None: continue
        uv,valid=project_expanded(x,*cam)
        free=~(held|touch).any(1)&~contact[:,1]
        width=np.abs(q[:,6:]).sum(1)
        rel=(xyz-x[:,None])@Rotation.from_rotvec(q[:,3:6]).as_matrix()
        n=len(a)
        centers=np.arange(16,n-15)
        if not len(centers):continue
        lo,hi=centers-16,centers+16
        span=count_true(~valid,lo,hi+1)==0
        distance=np.minimum(np.linalg.norm(x[centers]-x[lo],axis=1),np.linalg.norm(x[hi]-x[centers],axis=1))
        separation=np.linalg.norm(x[hi]-x[lo],axis=1)
        px=np.linalg.norm(uv[hi]-uv[lo],axis=1)
        vel=np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1)*20
        speed=np.maximum(vel[centers-1],vel[centers])
        quality=separation-np.minimum(speed,.5)*.20
        span &= (distance>=.025)&(separation>=.07)&(px>=7)
        before=[e['command'] for e in EVENTS[rid] if e['event']=='GRASP_COMPLETE' and e.get('command') is not None]
        pre=np.asarray([any(t+16<=c<=t+36 for c in before) for t in centers])
        o=(count_true(~free,lo,hi+1)==0)&(count_true(a[:,6]>=0,lo,hi)==0)
        for key,mask,j in [('R1',o&pre,None),('R2',o&~pre,None)]+[
                ('R3',(count_true(~(held[:,j]&(held.sum(1)==1)&(width<=.077)&~contact[:,0]&~contact[:,2+j]),lo,hi+1)==0)
                      &(count_true(a[:,6]<=0,lo,hi)==0),j) for j in range(len(names))]:
            candidates=np.flatnonzero(span&mask)
            if j is not None and len(candidates):
                inds=lo[candidates,None]+np.arange(33)
                delta=rel[inds,j]-rel[centers[candidates],None,j]
                candidates=candidates[np.linalg.norm(delta,axis=2).max(1)<=.015]
            if not len(candidates):continue
            k=int(candidates[np.argmax(quality[candidates])]);score=float(quality[k])
            group=(r['task'],key)
            if group not in best or best[group][0]<score:
                best[group]=(score,dict(row=r,t=int(centers[k]),kind=key,object=names[j] if j is not None else None,
                                         archived_center_speed_m_s=float(speed[k])))
        # R4 only choose archived verified release with a target predicate already true before OPEN.
        from v21_build_operations import GOALS
        for item in ADMITTED[rid]:
            ev=item.get('event') or {}
            if ev.get('event')!='RELEASE_COMPLETE' or ev.get('object') not in names or ev.get('command') is None:continue
            t=ev['command'];j=names.index(ev['object'])
            gi=[i for i,g in enumerate(GOALS[r['task'],r['episode']]) if g[1]==names[j] and g[0] in ('on','in')]
            if t<1 or ev['t']+16>n or not gi or not goals[t,gi].all() or not held[t,j] or not contact[t,2+j]:continue
            e=ev['t']
            if not (free[e:e+17].all() and (a[e:e+16,6]<0).all() and valid[e:e+17].all()
                    and np.linalg.norm(x[e+16]-x[e])>=.025):continue
            group=(r['task'],'R4')
            if group not in best:
                best[group]=(0,dict(row=r,t=t,kind='R4',object=names[j],release_end=e,goal_indices=gi))
    return best


def choose(workers):
    settings()
    ids=[i for i,r in CATALOG.items() if r['source']=='expert']
    best={}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(select_part,(ids[i:i+8] for i in range(0,len(ids),8))):
            for key,candidate in part.items():
                if key not in best or best[key][0]<candidate[0]:
                    best[key]=candidate
    return [best[key][1] for key in sorted(best)]


def snapshot(env,adapter,obj):
    obs,b=adapter.capture(obj)
    saved=dict(physics=physics(env),control=control_state(env),site=env.sim.model.site_rgba.copy(),
               recent={k:deepcopy(v) for k,v in vars(env.robots[0]).items() if k.startswith('recent_')},
               mutable={k:getattr(env.sim.model,k).copy() for k in ('body_pos','body_quat','site_pos','site_quat','cam_pos','cam_quat','cam_fovy')},
               obs=obs,boundary=b)
    return saved


def restore(env,adapter,saved,obj):
    for key,x in saved['mutable'].items():
        getattr(env.sim.model,key)[:]=x
    env.sim.model.site_rgba[:]=saved['site']
    set_physics(env,saved['physics'])
    set_control_state(env,saved['control'])
    for k,v in saved['recent'].items():
        setattr(env.robots[0],k,deepcopy(v))
    obs,b=adapter.capture(obj)
    if not (np.array_equal(physics(env),saved['physics']) and np.array_equal(obs.proprio,saved['obs'].proprio)
            and np.array_equal(obs.mask,saved['obs'].mask) and np.array_equal(obs.finger_uv,saved['obs'].finger_uv)
            and all(np.array_equal(x,y) for x,y in zip(obs.views,saved['obs'].views,strict=True))
            and np.array_equal(b.held,saved['boundary'].held) and np.array_equal(b.objects,saved['boundary'].objects)):
        raise ValueError('exact live fork restore failed')
    return obs,b


class ContactProbe(ValContact):
    def exec_step(self, action, target):
        self.target = target
        self.external = []
        self.hits = []
        self.pick = []
        return super().execute(action)

    def _sample(self,*args,**kwargs):
        result=super()._sample(*args,**kwargs)
        holding=[]
        own=set(self.targets[self.target]['geoms']) if self.target is not None else set()
        for i,c in enumerate(self.data.contact[:self.data.ncon]):
            a,b=int(c.geom1),int(c.geom2)
            if c.efc_address<0:continue
            mujoco.mj_contactForce(self.model,self.data,i,self.force)
            force=float(self.force[0])
            if (a in own and b not in self.robot and b not in own) or (b in own and a not in self.robot and a not in own):
                self.external.append((self.ticks,self.names[a],self.names[b],force))
            if (a in self.robot and b not in self.robot and 'robot0' not in self.names[b][0]) or (
                    b in self.robot and a not in self.robot and 'robot0' not in self.names[a][0]):
                pair=(self.ticks,self.names[a],self.names[b],force)
                if a in own or b in own:
                    robot=a if a in self.robot else b
                    if self.robot[robot]=='hand':
                        holding.append(pair)
                        continue
                self.hits.append(pair)
        self.pick.extend(holding)
        return result


def commands(q,reference,grip,controller):
    target=Rotation.from_rotvec(reference[3:6])
    current=Rotation.from_rotvec(q[3:6])
    rot=(target*current.inv()).as_rotvec()
    if not np.any(rot):
        old=getattr(controller,'goal_ori',None)
        if old is not None and not np.allclose(old,target.as_matrix(),rtol=0,atol=1e-8):
            # OSC zero means hold its previous orientation. Send a negligible explicit delta.
            rot[0]=ROT_EPS
    raw=np.r_[(reference[:3]-q[:3])/TRACK['translation_m'],rot/TRACK['rotation_rad'],grip]
    return raw,np.clip(raw,-1,1)


def arm_mask(adapter):
    from robosuite.utils.camera_utils import get_camera_segmentation
    seg=get_camera_segmentation(adapter.replica.sim,'agentview',128,128)
    return (seg[...,0]==int(mujoco.mjtObj.mjOBJ_GEOM))&np.isin(seg[...,1],adapter.geometry.visible[0])


def run_attempt(job):
    out,case,egl=job
    os.environ['MUJOCO_EGL_DEVICE_ID']=str(egl)
    os.environ['CUDA_VISIBLE_DEVICES']=str(egl)
    r,t,kind,obj=(case[k] for k in ('row','t','kind','object'))
    folder=out/case.get('folder',f"task{r['task']}_{kind}")
    folder.mkdir(exist_ok=False)
    report=dict(task=r['task'],episode=r['episode'],row=r['row'],source='expert',kind=kind,object=obj,
                archived_t=t,status='attempted',branches=[])
    start=time.monotonic()
    env=rep=None
    try:
        with h5py.File(r['raw']) as f,h5py.File(r['path']) as c:
            demo=f[f"data/demo_{r['episode']}"]
            xml=local_model(demo.attrs['model_file']);states=demo['states'][:]
            actions,qref,xref,iref,oref,site=(c[k][:] for k in ('actions','proprio','arm_xyz','sim_integration_state','objects','site_rgba'))
            reference_rgb=[c[k][t] for k in ('agentview_rgb','eye_in_hand_rgb')]
            assert np.array_equal(actions,demo['actions'][1:len(actions)+1])
        replay_from=max(0,t-case['warm_prefix']) if 'warm_prefix' in case else 0
        env=make_env(r,xml,states,site[replay_from],actions,replay_from)
        rep=make_env(r,xml,states,site[replay_from],actions,replay_from)
        adapter=ResyncObservationAdapter(env,rep)
        # Re-create the controller on the beginning of the real transcript, then keep live solver history.
        if replay_from==0:
            env.robots[0].gripper.current_action=np.zeros_like(env.robots[0].gripper.current_action)
        for action in actions[replay_from:t]: env.step(action.copy())
        report['controller_replayed_from_archive_observation']=replay_from
        saved=snapshot(env,adapter,obj)
        shot,bound=saved['obs'],saved['boundary']
        j=adapter.geometry.names.index(obj) if obj else None
        delta=float(np.linalg.norm(shot.proprio[:3]-qref[t,:3]))
        report.update(archive_eef_error_m=delta, archive_finger_error_m=float(np.abs(shot.proprio[6:]-qref[t,6:]).max()),
                      archive_sim_state_max_delta=float(np.abs(saved['physics']-iref[t]).max()),
                      archive_object_error_m=float(np.linalg.norm(bound.objects-oref[t],axis=1).max()),
                      archive_rgb_mean_abs=[float(np.abs(a.astype(float)-b).mean()) for a,b in zip(shot.views,reference_rgb)])
        if (kind in ('R1','R2') and (bound.held.any() or bound.touched.any())) or (j is not None and not bound.held[j]):
            report['status']='physical_precondition_failed';return report
        if delta>.04 or report['archive_object_error_m']>.05:
            report['status']='archive_deviation_outside_pilot_envelope';return report
        # Fork from the new live state; distinguish it from the archived frame whenever they differ.
        fingerprints=[]
        smoke=actions[t:min(len(actions),t+2)]
        for _ in range(2):
            restore(env,adapter,saved,obj)
            for action in smoke: env.step(action.copy())
            fingerprints.append((physics(env),control_state(env)))
        if not np.array_equal(fingerprints[0][0],fingerprints[1][0]) or pickle.dumps(fingerprints[0][1])!=pickle.dumps(fingerprints[1][1]):
            report['status']='same_action_repeat_failed';return report
        fp=sha256(pickle.dumps(saved,protocol=5)).hexdigest()
        with (folder/'initial_runtime_snapshot.pkl').open('wb') as f:pickle.dump(saved,f,protocol=5)
        report.update(status='recovered',initial_fingerprint=fp)
        cam=shot.cameras[0]
        directions=case.get('directions',(-1,1) if kind!='R4' else (1,))
        reference_steps=case.get('reference_steps',TRACK['reference_steps'])
        results=[]
        for sign in directions:
            obs,b=restore(env,adapter,saved,obj)
            probe=ContactProbe(env,book=r['task']==9)
            release_n=0
            if kind=='R4':
                from v2_event_prescription_physics import body_geoms,find_body,record_contacts
                force=np.zeros(6)
                body=find_body(probe.model,obj)
                names=[mujoco.mj_id2name(probe.model,mujoco.mjtObj.mjOBJ_BODY,i) or '' for i in range(probe.model.nbody)]
                support=record_contacts(probe.model,probe.data,probe.data.contact[:probe.data.ncon],names,probe.robot,force)
                weight=float(probe.model.body_subtreemass[body]*np.linalg.norm(probe.model.opt.gravity))
                destination=set().union(*(body_geoms(probe.model,find_body(probe.model,probe.goals[k][2])) for k in case['goal_indices']))
                supported=sum(load for gi in body_geoms(probe.model,body) for other,_,load in support[gi] if other in destination)
                if not (supported>=.1*weight and all(env.env._eval_predicate(probe.goals[k]) for k in case['goal_indices'])):
                    report['status']='runtime_support_not_verified';return report
                report['support_load_n']=supported
                guard=OracleStop('RELEASE_COMPLETE',j,b)
                gpath=list(range(t+1,case['release_end']+1))
                gpath.extend([case['release_end']]*3)
            else:
                guard=None;gpath=[]
            route0=case['release_end'] if kind=='R4' else t
            idx=route0+sign*np.arange(reference_steps+1)
            ref=[qref[k] for k in gpath]
            ref.extend(qref[idx[min(i+TRACK['lookahead']-1,reference_steps)]] for i in range(1,reference_steps+1))
            ref.extend([qref[idx[-1]]]*TRACK['tail'])
            executed=[];unclipped=[];states_live=[physics(env)];observed=[b.arm]; qs=[obs.proprio]
            views=[obs.views]; masks=[obs.mask]; arms=[arm_mask(adapter)];hold=[b.held];obj_pos=[b.objects]
            fingers=[obs.finger_uv]; finger_valid=[obs.keypoint_valid]; touched=[b.touched]
            boundary_pairs=[b.native_prefix_contacts]; substeps=[]
            count=len(gpath)+reference_steps+TRACK['tail']
            branch_start=time.monotonic()
            approach_pos=np.asarray(ref)
            for i in range(count):
                p=ref[min(i,len(ref)-1)]
                raw,cmd=commands(obs.proprio,p,1 if kind=='R3' else -1,env.robots[0].controller)
                probe.exec_step(cmd,obj)
                active_obj=obj
                obs,b=adapter.capture(active_obj)
                executed.append(cmd);unclipped.append(raw); states_live.append(physics(env));observed.append(b.arm)
                qs.append(obs.proprio);views.append(obs.views);masks.append(obs.mask);arms.append(arm_mask(adapter))
                hold.append(b.held);obj_pos.append(b.objects); touched.append(b.touched)
                fingers.append(obs.finger_uv);finger_valid.append(obs.keypoint_valid)
                boundary_pairs.append(b.native_prefix_contacts)
                substeps.append(dict(obstacle=probe.hits,object_external=probe.external,hand_target=probe.pick,
                                     ticks=probe.ticks,goal=probe.rows[-1]['goals'],target_touch=sorted(probe.touched)))
                if guard is not None:
                    if guard.update(cmd,b):
                        release_n=i+1
                        guard=None
                    elif i+1==len(gpath):
                        break
            observed=np.asarray(observed); qs=np.asarray(qs); holds=np.asarray(hold)
            uv,valid=project_expanded(observed,*cam)
            plan=xref[idx]; plan_uv,_=project_expanded(plan,*cam)
            motion=observed[release_n:] if kind=='R4' else observed
            motion_uv=uv[release_n:] if kind=='R4' else uv
            metric_n=min(len(motion),reference_steps+1)
            near_m=np.linalg.norm(motion[:metric_n,None]-plan[None],axis=2).min(1)
            near_px=np.linalg.norm(motion_uv[:metric_n,None]-plan_uv[None],axis=2).min(1)
            end_m=float(np.linalg.norm(observed[-1]-plan[-1]))
            end_px=float(np.linalg.norm(uv[-1]-plan_uv[-1]))
            dot=float(np.dot(motion[-1]-motion[0],plan[-1]-plan[0]))
            peak=max((p[-1] for s in substeps for p in s['obstacle']),default=0.)
            external=max((p[-1] for s in substeps for p in s['object_external']),default=0.)
            slip=0.
            if kind=='R3':
                relative=(np.asarray(obj_pos)[:,j]-observed)[:,None]@Rotation.from_rotvec(qs[:,3:6]).as_matrix()
                slip=float(np.linalg.norm(relative-relative[0],axis=2).max())
                grip_ok=bool(holds[:,j].all() and (holds.sum(1)==1).all() and
                             (np.abs(qs[:,6:]).sum(1)<=.077).all() and slip<=.02)
            elif kind=='R4':
                grip_ok=bool(release_n and not holds[release_n:].any() and
                            all(all(s['goal'][k] for k in case['goal_indices']) for s in substeps[release_n-1:]))
            else:grip_ok=not holds.any() and not any(s['target_touch'] for s in substeps)
            branch=dict(sign=sign,steps=len(executed),initial_fingerprint=fp,
                        tracking=TRACK|dict(reference_steps=reference_steps),end_m=end_m,end_px=end_px,p95_m=float(np.percentile(near_m,95)),
                        p95_px=float(np.percentile(near_px,95)),direction_dot=dot,grip_ok=grip_ok,
                        object_relative_slip_m=slip,obstacle_peak_n=peak,object_external_peak_n=external,
                        clip_steps=int(np.any(np.abs(unclipped)>1,axis=1).sum()),release_complete_t=release_n,
                        geometry_in_range=bool(valid.all()),sufficient_steps=len(motion)>=17)
            branch['quality_pass']=bool(valid.all() and grip_ok and dot>0 and len(motion)>=17 and peak<COLLISION_N
                     and bool(np.asarray(finger_valid).all()) and (kind!='R3' or external<=1e-6) and end_m<=.02 and end_px<=4
                     and branch['p95_m']<=.03 and branch['p95_px']<=6)
            name='forward' if sign==1 else 'reverse'
            arm_rgb=np.asarray(views)[:,0]; wrist_rgb=np.asarray(views)[:,1]
            video=folder/f'{name}_executed.mp4'
            with imageio.get_writer(video,fps=20,codec='libx264',pixelformat='yuv420p',macro_block_size=1) as writer:
                for f in np.concatenate([arm_rgb,wrist_rgb],axis=2):writer.append_data(f)
            file=folder/f'{name}_synced.h5'
            with h5py.File(file,'x') as f:
                for key,x in dict(agentview_rgb=arm_rgb,eye_in_hand_rgb=wrist_rgb,actions=executed,unclipped=unclipped,
                                  proprio=qs,arm_xyz=observed,arm_uv=uv,object_mask=masks,object_positions=obj_pos,
                                  held=hold,touched=touched,arm_mask=arms,current_finger_uv=fingers,keypoint_valid=finger_valid,
                                  sim_integration_state=states_live,plan_xyz=plan,plan_uv=plan_uv).items():
                    f.create_dataset(key,data=x,compression='lzf')
                f.attrs['episode_train_source']=r['episode'];f.attrs['observation_transition']='obs[t] -> actions[t] -> obs[t+1]'
                f.attrs['initial_fingerprint']=fp
                f.attrs['source']='reverse-expert-pilot';f.attrs['object']=obj or ''
                f.attrs['task']=r['task'];f.attrs['names']=json.dumps(adapter.geometry.names)
                f.create_dataset('frame_index',data=np.arange(len(qs)))
                f.create_dataset('camera_position',data=cam[0]);f.create_dataset('camera_rotation',data=cam[1])
                f.attrs['camera_fovy']=cam[2]
            save(folder/f'{name}_contacts.json',dict(boundary=boundary_pairs,substep=substeps))
            branch.update(file=str(file),video=str(video),seconds=time.monotonic()-branch_start,
                          operation=[release_n,len(executed)] if valid.all() else None,
                          path=(condition_path(motion_uv)[:,:2]*127).tolist() if valid.all() else None,
                          mode='MOVE_CLOSED' if kind=='R3' else 'MOVE_OPEN',
                          release_diagnostic=(dict(operation=[0,release_n],mode='RELEASE',tail_candidate=release_n in (4,8,12),
                                               path=(condition_path(uv[:release_n+1])[:,:2]*127).tolist())
                                              if kind=='R4' and release_n and valid[:release_n+1].all() else None))
            report['branches'].append(branch)
            results.append((motion,motion_uv))
        if len(results)==2:
            a,b=results
            n=min(17,len(a[0]),len(b[0]))
            d=float(np.linalg.norm(a[0][:n]-b[0][:n],axis=1).max())
            dpx=float(np.linalg.norm(a[1][:n]-b[1][:n],axis=1).max())
            report['pair']=dict(first16_max_m=d,first16_max_px=dpx,semantics='opposite_directions_different_endpoints',
                                both_started_identical=bool(len({x['initial_fingerprint'] for x in report['branches']})==1),
                                passed=bool(n==17 and d>=.035 and dpx>=6 and all(b['quality_pass'] for b in report['branches'])))
        return report
    except Exception as exc:
        report.update(status='error',error=repr(exc))
        return report
    finally:
        report['seconds']=time.monotonic()-start
        save(folder/'attempt.json',report)
        for sim in (env,rep):
            if sim is not None:sim.close()


def run_group(jobs):
    return [run_attempt(job) for job in jobs]


def main(out,workers,retry=None):
    dest=out/'reverse_pilot';dest.mkdir(exist_ok=True)
    assert not any(dest.iterdir())
    if retry is None:
        entries=choose(max(8,workers))
    else:
        settings()
        from v21_build_operations import GOALS
        entries=[]
        for prev in json.loads(retry.read_text()):
            rid=prev['source_row']
            case=dict(row=CATALOG[rid],kind=prev['kind'],t=prev['t'],object=prev['object'])
            if prev['kind']=='R4':
                ev=next(o['event'] for o in ADMITTED[rid] if (o.get('event') or {}).get('event')=='RELEASE_COMPLETE'
                        and o['event']['command']==prev['t'] and o['object']==prev['object'])
                case.update(release_end=ev['t'],goal_indices=[i for i,g in enumerate(GOALS[prev['task'],CATALOG[rid]['episode']])
                                         if g[1]==prev['object'] and g[0] in ('on','in')])
            entries.append(case)
    assert len(entries)<=50
    save(dest/'predeclared_attempts.json',[dict(source_row=x['row']['row'],task=x['row']['task'],kind=x['kind'],t=x['t'],
          object=x['object'],controller=TRACK,release_end=x.get('release_end'),goal_indices=x.get('goal_indices')) for x in entries])
    # Each EGL process is launched fresh. One process per render GPU avoids shared driver display state.
    devices=[int(x) for x in os.environ.get('V21_EGL_DEVICES','6').split(',')]
    groups=[[(dest,x,dev) for x in entries[i::len(devices)]] for i,dev in enumerate(devices)]
    with ProcessPoolExecutor(max_workers=min(workers,len(devices)),mp_context=multiprocessing.get_context('spawn')) as p:
        attempts=[item for group in p.map(run_group,groups) for item in group]
    attempts.sort(key=lambda a:(a['task'],a['kind']))
    rows=[dict(row=x['row'],kind=x['kind'],object=x['object'],task=x['task'],episode=x['episode'],**branch)
          for x in attempts for branch in x['branches'] if branch['quality_pass']]
    pairs=[dict(task=x['task'],episode=x['episode'],row=x['row'],kind=x['kind'],branches=x['branches'],**x['pair'])
           for x in attempts if x.get('pair',{}).get('passed')]
    save(dest/'pilot_manifest.json',dict(bounds=TRACK,attempts=attempts,D6=rows,D7=pairs,
                                        statuses=Counter(x['status'] for x in attempts),training_admission=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--retry-from',type=Path)
    a=p.parse_args()
    main(a.out,a.workers,a.retry_from)
