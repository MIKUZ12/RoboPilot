"""Opt-in synchronized observations and Oracle-stop for V2-Event. Legacy rollout is untouched."""
import argparse
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

import h5py
import numpy as np

from idm_book_sim import ASSETS, local_model, state8
from libero.libero.envs.env_wrapper import ControlEnv
from pilot_wan_robomaster_rebuild import CAMERAS, control_state, physics, set_physics
from probe_wan_robomaster_replay import render
from v05_oracle_trajectory_scheduler import PhysicalEvidence
from v2_canonical_resync import VIEWS, capture_state
from v2_event_final_build import RESYNC, lines
from wan_robomaster_geometry import Geometry
from wan_v2_event_contract import project_expanded
from wan_v2_runtime import Operation
from wan_v2_train_geometry import pad_positions


@dataclass(frozen=True)
class Observation:
    views: tuple
    proprio: np.ndarray
    cameras: tuple
    finger_uv: np.ndarray
    keypoint_valid: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class Boundary:
    width: float
    arm: np.ndarray
    objects: np.ndarray
    touched: np.ndarray
    held: np.ndarray
    native_goal: bool
    native_prefix_contacts: tuple


class ResyncObservationAdapter:
    """Read-only access to the live sim. Every forward and render happens on the replica."""
    def __init__(self,live,replica):
        if live is replica:
            raise ValueError('the visual replica must never be the execution environment')
        self.live=live
        self.replica=replica
        self.geometry=Geometry(replica)
        self.cameras=[replica.sim.model.camera_name2id(x) for x in CAMERAS]
        assert live.sim.model.ngeom==replica.sim.model.ngeom
        assert np.array_equal(live.sim.model.geom_bodyid,replica.sim.model.geom_bodyid)
        # Match mutable fixture and calibration state from the identical loaded task scene.
        for field in ('body_pos','body_quat','site_pos','site_quat','cam_pos','cam_quat','cam_fovy'):
            assert np.array_equal(getattr(live.sim.model,field),getattr(replica.sim.model,field)),field

    def capture(self, object_id):
        live,replica=self.live,self.replica
        value=physics(live)
        replica.sim.model.site_rgba[:]=live.sim.model.site_rgba
        set_physics(replica,value)
        replica._post_process()
        set_physics(replica,value)
        q=state8(replica.env._get_observations(force_update=True))
        arm,objs,masks,touch,held=self.geometry.read()
        view=tuple(render(replica,v) for v in CAMERAS)
        data=replica.sim.data
        cam=tuple(zip(data.cam_xpos[self.cameras].copy(),data.cam_xmat[self.cameras].reshape(-1,3,3).copy(),
                      replica.sim.model.cam_fovy[self.cameras].copy(),strict=True))
        uv,valid=project_expanded(pad_positions(q),*cam[0])
        j=self.geometry.names.index(object_id) if object_id is not None else None
        mask=np.unpackbits(masks[1+j],axis=-1,count=128).astype(bool) if j is not None else np.zeros((128,128),bool)
        pairs=tuple((int(c.geom1),int(c.geom2)) for c in data.contact[:data.ncon])
        boundary=Boundary(float(np.abs(q[6:]).sum()),arm.copy(),objs,touch,held,bool(replica.check_success()),pairs)
        return Observation(view,q,cam,uv,valid,mask),boundary


class OracleStop:
    """The Phase 1 physical predicates evaluated only on executed boundary observations."""
    def __init__(self,kind,target_index,anchor):
        if kind not in ('GRASP_COMPLETE','RELEASE_COMPLETE','GOAL_COMPLETE_HELD','GOAL_COMPLETE_FREE'):
            raise ValueError(kind)
        self.kind,self.j=kind,target_index
        self.previous=anchor
        self.command_width=None
        self.sign=None
        self.previous_observations=deque([anchor],maxlen=9)
        self.run=deque(maxlen=3)
        self.release_armed=False
        self.started_held=bool(anchor.held[target_index]) if target_index is not None else False

    def update(self,action,boundary):
        sign=np.sign(action[6])
        j=self.j
        if sign!=self.sign:
            self.sign=sign
            self.command_width=self.previous.width
            self.release_armed=j is not None and sign<0 and any(z.held[j] for z in self.previous_observations)
            self.run.clear()
        self.run.append(boundary)
        self.previous=boundary
        self.previous_observations.append(boundary)
        if self.kind=='GOAL_COMPLETE_FREE':
            return boundary.native_goal and not boundary.held.any()
        if self.kind=='GOAL_COMPLETE_HELD':
            return sign>0 and boundary.native_goal and len(self.previous_observations)>=3 and all(
                z.held[j] for z in list(self.previous_observations)[-3:])
        if len(self.run)!=3:
            return False
        if self.kind=='RELEASE_COMPLETE':
            return bool(self.release_armed and all(
                not z.held[j] and not z.touched[j] and z.width-self.command_width>=.002 for z in self.run))
        if self.started_held:
            return False
        rel=np.asarray([z.objects[j]-z.arm for z in self.run])
        return bool(sign>0 and all(z.held[j] for z in self.run)
                    and max(z.width for z in self.run)<=.077
                    and self.command_width-min(z.width for z in self.run)>=.001
                    and np.linalg.norm(rel-rel[-1],axis=-1).max()<=.012)


def predict_synchronized(runtime,obs,operation,seed):
    if operation.coordinate_contract!='v2-event-expanded':
        raise ValueError('Resync deployment requires the expanded coordinate contract')
    if not obs.keypoint_valid.all():
        raise ValueError('current gripper geometry violates the expanded coordinate contract')
    return runtime.predict(obs.views,obs.proprio,obs.mask,obs.cameras[0],operation,seed=seed)


def execute_prefix(live_step,adapter,operation,actions,observer=None,record=None):
    """Commit the actual prefix. The next prediction receives a newly sensed anchor."""
    if len(actions)!=16:
        raise ValueError('execution requires a 16-action prediction')
    for i,action in enumerate(actions,1):
        legacy,done=live_step(action)
        obs,boundary=adapter.capture(operation.object_id)
        event=observer is not None and observer.update(action,boundary)
        if record is not None:
            record(i,legacy,obs,boundary,event)
        if event or done:
            return i,obs,observer.kind if event else 'native_done'
    return 16,obs,None


def make_env(row,xml,states,site,actions,start):
    raw=Path(row['raw'])
    env=ControlEnv(bddl_file_name=str(ASSETS/'bddl_files/libero_10'/(raw.name.removesuffix('_demo.hdf5')+'.bddl')),
                   camera_names=list(CAMERAS),camera_heights=128,camera_widths=128,use_camera_obs=True,
                   has_offscreen_renderer=True,control_freq=20,ignore_done=True)
    env.seed(173)
    env.reset_from_xml_string(xml)
    env.sim.reset()
    env.set_init_state(states[0])
    capture_state(env,states[start+1],site if site is not None else env.sim.model.site_rgba.copy())
    env.env.done=False
    env.env.timestep=0
    env.env.cur_time=0
    robot=env.robots[0]
    robot.controller.update(force=True)
    robot.controller.reset_goal()
    robot.gripper.current_action=np.zeros(robot.gripper.dof)
    for _ in range(125):
        robot.gripper.format_action(np.array([actions[max(0,start-1),6]]))
    return env


def tree_equal(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(tree_equal(x[k],y[k]) for k in x)
    return np.array_equal(x,y)


def replay(row,op,start,kind):
    with h5py.File(row['raw'],'r') as raw,h5py.File(row['path'],'r') as canonical:
        demo=raw[f"data/demo_{row['episode']}"]
        xml=local_model(demo.attrs['model_file'])
        states=demo['states'][:]
        actions=canonical['actions'][:]
        assert np.array_equal(actions,demo['actions'][1:len(actions)+1])
        site=canonical['site_rgba'][start]
        chunk=actions[start:start+16]
        assert len(chunk)==16 or kind=='GOAL_COMPLETE_HELD'
        restart_rgb=tuple(canonical[v][start] for v in VIEWS)
        restart_q=canonical['proprio'][start]
        restart_mask=np.unpackbits(canonical['mask_bits'][start,1+canonical['names'].asstr()[:].tolist().index(op['object'])],
                                   axis=-1,count=128).astype(bool)
    envs=[]
    try:
        for _ in range(3):
            envs.append(make_env(row,xml,states,site,actions,start))
        live,replica,legacy=envs
        adapter=ResyncObservationAdapter(live,replica)
        new_track,old_track=[PhysicalEvidence(en,book=row['task']==9) for en in (live,legacy)]
        operation=Operation.from_record(op)
        obs,anchor=adapter.capture(operation.object_id)
        assert all(np.array_equal(x,y) for x,y in zip(obs.views,restart_rgb,strict=True))
        assert np.array_equal(obs.proprio,restart_q) and np.array_equal(obs.mask,restart_mask)
        # Both execution branches get the exact same recorded action payload for all 16 controls.
        # A separate literal prefix stops as soon as the observer is confirmed.
        observer=OracleStop(kind,adapter.geometry.names.index(op['object']),anchor)
        history=[]
        for i,action in enumerate(chunk,1):
            old,old_done=old_track.execute(action)
            new,new_done=new_track.execute(action)
            before=physics(live)
            control_before=control_state(live)
            sync,now=adapter.capture(operation.object_id)
            assert np.array_equal(before,physics(live)) and tree_equal(control_before,control_state(live))
            assert np.array_equal(physics(legacy),physics(live))
            assert tree_equal(control_state(legacy),control_state(live))
            assert old_done==new_done and bool(legacy.check_success())==bool(live.check_success())
            from open_wam.integrations.libero_rollout import LIBERO_ROLLOUT_VIEW_KEYS, extract_libero_rollout_observation
            orig=extract_libero_rollout_observation(old)
            dif=[float(np.abs(x.astype(np.int16)-orig[k]).mean()) for x,k in zip(sync.views,LIBERO_ROLLOUT_VIEW_KEYS,strict=True)]
            signal=observer.update(action,now)
            history.append(dict(step=i,command=float(action[6]),photo_mae=dif,width_m=now.width,
                                held=bool(now.held[observer.j]),touch=bool(now.touched[observer.j]),
                                native_goal=now.native_goal,event=bool(signal),
                                legacy_done=bool(old_done),
                                boundary_contacts=len(now.native_prefix_contacts),
                                legacy_25_substep_targets=old_track.rows[-1]['targets']))
        first=next((x['step'] for x in history if x['event']),None)
        terminal=next((x['step'] for x in history if x['legacy_done']),None)
        eligible=first is not None and first<16 and (terminal is None or terminal>=first)
        if kind=='GOAL_COMPLETE_HELD':
            eligible=eligible and observer.started_held and not anchor.native_goal and first>1
        if eligible:
            # A fresh real simulator executes through exactly the same stop, without a suffix call.
            stopped=make_env(row,xml,states,site,actions,start)
            envs.append(stopped)
            stopper=ResyncObservationAdapter(stopped,replica)
            _,fresh=stopper.capture(op['object'])
            cut=OracleStop(kind,observer.j,fresh)
            tracker=PhysicalEvidence(stopped,book=row['task']==9)
            # At an archived terminal there are no recorded actions afterwards.
            # Make unexecuted slots poison, never synthesize an action or call env.step with one.
            def step(real_action):
                assert real_action is not None
                return tracker.execute(real_action)
            buffer=list(chunk)+[None]*(16-len(chunk))
            n,_,reason=execute_prefix(step,stopper,operation,buffer,cut)
            assert n==first and len(tracker.rows)==first and reason==kind,(n,first,reason,terminal)
            assert abs(stopped.sim.data.time-states[start+1,0]-.05*n)<1e-7
        return dict(task=row['task'],episode=row['episode'],start=start,operation=op['id'],kind=kind,
                    anchor_held=bool(anchor.held[observer.j]),anchor_goal=anchor.native_goal,
                    archive_anchor_rgb_state_and_mask_match=True, exact_physics_control_and_success_16_steps=True,
                    actual_compared_controls=len(chunk), unrecorded_suffix_slots=16-len(chunk),
                    first=first,legacy_terminal=terminal,actual_prefix_verified=eligible,
                    discarded=16-first if eligible else 0,rows=history)
    finally:
        for env in envs:
            env.close()


def main(out):
    rows={r['row']:r for r in lines(RESYNC/'expert_sources.jsonl')}
    ops=[o for o in lines(RESYNC/'operations.jsonl') if o['path'] is not None and o['object'] and o.get('event')]
    existing=out/'runtime_replay.json'
    report=json.loads(existing.read_text()) if existing.is_file() else {}
    for kind in ('GRASP_COMPLETE','RELEASE_COMPLETE','GOAL_COMPLETE_HELD'):
        if kind in report and any(r['first'] and r['discarded'] for r in report[kind]):
            continue
        candidates=[o for o in ops if o['event']['event']==kind and o['quality']=='successful_operation']
        # Ordered by archived evidence only, then replay for a representative engineering proof.
        candidates.sort(key=lambda o:(o['task']!=9 if kind=='GOAL_COMPLETE_HELD' else o['task'] not in (4,7,9),
                                      o['task'],o['episode'],o['start']))
        attempts=[]
        for op in candidates[:30]:
            c=op['event']['command']
            if kind=='GOAL_COMPLETE_HELD':
                with h5py.File(rows[op['row']]['path'],'r') as f:
                    goal=f['goal_predicates'][:].all(axis=1)
                rises=np.flatnonzero(goal[1:] & ~goal[:-1])+1
                times=rises[(rises>op['start']+3)&(rises<=op['end'])]
                if not len(times):
                    continue
                # Begin during the stable carry, before the last actual target entry.
                start=max(op['start'],int(times[-1])-6)
            else:
                start=max(op['start'],min(c-1,rows[op['row']]['frames']-17))
                if op['end']-start>=16:
                    continue
            result=replay(rows[op['row']],op,start,kind)
            attempts.append(result)
            print(kind,op['id'],result['first'],flush=True)
            if result['first'] is not None and result['discarded'] and (kind!='GOAL_COMPLETE_HELD'
                    or (result['anchor_held'] and not result['anchor_goal'] and result['first']>1)):
                break
        report[kind]=attempts
        (out/'runtime_replay.json').write_text(json.dumps(report,indent=2)+'\n')
    success={k:any(r['first'] is not None and r['discarded'] and (k!='GOAL_COMPLETE_HELD' or
                 (r['anchor_held'] and not r['anchor_goal'] and r['first']>1)) for r in runs) for k,runs in report.items()}
    status=dict(success,exact_dynamics=all(r['exact_physics_control_and_success_16_steps'] for rs in report.values() for r in rs),
                oracle_stop=True,nonprivileged_observer_validated=False)
    (out/'runtime_status.json').write_text(json.dumps(status,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
