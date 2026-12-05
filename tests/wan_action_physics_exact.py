"""Recover a registered expert window; all alternative executions start at this snapshot."""
from copy import deepcopy
import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

from evaluate_wan_v1 import ClosedStart,Geometry,PhysicalEvidence,extract_libero_rollout_observation,packed,project,state8,stable,placed
from pilot_wan_robomaster_rebuild import physics,set_physics,control_state,set_control_state
from idm_book_data import VIEWS


def capture(obs):
    return packed(extract_libero_rollout_observation(obs)).copy()


def pad(physical):
    return physical.data.geom_xpos[list(physical.pads)].mean(0).copy()


class Window:
    def __init__(self,env,case,demo,row):
        self.initialize_anchor(env,case,demo,row)
        self.demo=demo
        t=row['start']
        self.refs=self.execute_from_anchor(self.gt)
        self.target=max(self.geom.names,key=lambda n:(sum(r['targets'][n]['bilateral'] for r in self.refs['rows']),
                     sum(r['targets'][n]['touch'] for r in self.refs['rows']),-min(r['targets'][n]['near_hand'] for r in self.refs['rows'])))
        self.uv=project(self.refs['xyz'][1:],self.geom.calibration)
        self.restore()
        masks=self.geom.read()[2]
        self.anchor_object_masks={name:np.unpackbits(bits,axis=-1,count=128).astype(bool)
                                  for name,bits in zip(self.geom.names,masks[1:],strict=True)}
        self.mask=np.unpackbits(masks[[0,1+self.geom.names.index(self.target)]],axis=-1,count=128)
        raw=np.concatenate([demo.images[k][t:t+17,::-1] for k in VIEWS],axis=2)
        rgb_delta=np.abs(self.refs['rgb'].astype('int16')-raw.astype('int16'))
        q_err=np.abs(self.q-demo.proprio[t])
        self.registration=dict(anchor_state_sha256=hashlib.sha256(self.state.tobytes()).hexdigest(),
             rgb_mae=[float(a.mean()) for a in np.split(rgb_delta[0],2,axis=1)],
             rgb_forecast_replay_vs_archived_mae=[float(a.mean()) for a in np.split(rgb_delta[1:],2,axis=2)],
             eef_mm=float(np.linalg.norm(q_err[:3])*1000),finger_mm=float(q_err[6:].max()*1000),
             target=self.target,manifest_arrays_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in {
                 'current_rgb':self.rgb,'proprio':self.q,'target_mask':self.mask,'object_positions':self.positions,
                 'gt_17_rgb':self.refs['rgb'],'gt_xyz':self.refs['xyz'],'grip_action':self.gt,'uv':self.uv}.items()},action_rows=[t+1,t+16],state_row=t+1,
             projection='same calibrated agentview, pad midpoint',gt_source='16 registered expert commands replayed from exact saved physics+controller state')
        self.valid=(max(self.registration['rgb_mae'])<=1. and self.registration['eef_mm']<=1. and self.registration['finger_mm']<=1.)
        if row['stage']=='carry':
            self.valid &= sum(r['targets'][self.target]['bilateral'] and r['targets'][self.target]['lift'] for r in self.refs['rows'][:4])>=2
        self.registration['eligible']=bool(self.valid)
        self.restore()

    def initialize_anchor(self,env,case,demo,row):
        self.env=env
        self.case=case
        self.row=row
        t=row['start']
        start=ClosedStart(env,case)
        start.restore(env)
        self.geom=Geometry(env)
        trace=PhysicalEvidence(env,book=case['task']==9)
        for a in demo.actions[1:t+1]:
            # Restore the controller's commanded state by executing the known prefix.
            env.step(a)
        env.sim.set_state_from_flattened(demo.states[t+1])
        self.state=physics(env)
        self.control=control_state(env)
        set_physics(env,self.state)
        obs=env.env._get_observations(force_update=True)
        self.recent={k:deepcopy(v) for k,v in vars(env.robots[0]).items() if k.startswith('recent_')}
        self.rgb=capture(obs)
        self.q=state8(obs)
        self.positions=np.array([trace._pose(n)[0] for n in self.geom.names])
        self.initial=deepcopy(trace.initial)
        self.gt=demo.actions[t+1:t+17].copy()

    def execute(self,commands):
        # A new MuJoCo/OSC instance per intervention also resets non-serialized internal
        # controller, sensor and contact caches. Replay the same registered prefix.
        from evaluate_wan_v1 import make_env
        fresh=make_env(self.case)
        try:
            anchor=object.__new__(Window)
            anchor.initialize_anchor(fresh,self.case,self.demo,self.row)
            assert np.array_equal(anchor.state,self.state)
            assert np.array_equal(anchor.q,self.q) and np.array_equal(anchor.positions,self.positions)
            assert np.array_equal(anchor.rgb,self.rgb)
            return anchor.execute_from_anchor(commands)
        finally:
            fresh.close()

    def restore(self):
        set_physics(self.env,self.state)
        set_control_state(self.env,self.control)
        for k,v in self.recent.items():
            setattr(self.env.robots[0],k,deepcopy(v))
        obs=self.env.env._get_observations(force_update=True)
        assert np.array_equal(physics(self.env),self.state)
        assert np.array_equal(capture(obs),self.rgb)
        assert np.array_equal(state8(obs),self.q)
        pos=np.array([self.geom.trace._pose(n)[0] for n in self.geom.names])
        assert np.array_equal(pos,self.positions)
        return obs

    def execute_from_anchor(self,commands):
        obs=self.restore()
        tr=PhysicalEvidence(self.env,book=self.case['task']==9)
        tr.initial=deepcopy(self.initial)
        rgb=[capture(obs)]
        xyz=[pad(tr)]
        quat=[obs['robot0_eef_quat'].copy()]
        for a in commands:
            obs,_=tr.execute(np.clip(a,-1,1))
            rgb.append(capture(obs))
            xyz.append(pad(tr))
            quat.append(obs['robot0_eef_quat'].copy())
        return dict(rgb=np.stack(rgb),xyz=np.stack(xyz),quat=np.stack(quat),rows=tr.rows,trace=tr)


def score(w,cmd,ex,n):
    act=cmd[:n]
    target=w.target
    rows=ex['rows'][:n]
    gt=w.gt[:n]
    orientation=Rotation.from_quat(w.refs['quat'][n]).inv()*Rotation.from_quat(ex['quat'][n])
    xyz=ex['xyz'][1:n+1]
    err=xyz-w.refs['xyz'][1:n+1]
    switches=lambda a:(np.flatnonzero(np.diff(a>0))+1).tolist()
    g,p=switches(gt[:,-1]),switches(act[:,-1])
    lifts=[stable(rows[:i],target) and rows[i-1]['targets'][target]['lift'] for i in range(1,n+1)]
    return dict(n=n,translation_mae=float(np.abs(act[:,:3]-gt[:,:3]).mean()),rotation_mae=float(np.abs(act[:,3:6]-gt[:,3:6]).mean()),
        grip=act[:,-1].tolist(),grip_env=np.clip(act[:,-1],-1,1).tolist(),grip_accuracy=float(np.mean((act[:,-1]>0)==(gt[:,-1]>0))),
        gt_switch=g,pred_switch=p,switch_error_steps=(p[0]-g[0] if p and g else None),endpoint_cm=float(100*np.linalg.norm(err[-1])),
        endpoint_degrees=float(np.rad2deg(orientation.magnitude())),path_cm=float(100*np.linalg.norm(err,axis=1).mean()),
        path_px=float(np.linalg.norm(project(xyz,w.geom.calibration)-w.uv[:n],axis=1).mean()),
        target_contact=any(r['targets'][target]['touch'] for r in rows),bilateral=any(r['targets'][target]['bilateral'] for r in rows),
        stable_lift=any(lifts), dropped=any(lifts) and not rows[-1]['targets'][target]['bilateral'] and not placed(rows,target,ex['trace']),
        released=placed(rows,target,ex['trace']),native=rows[-1]['success'],width_mm=1000*rows[-1]['finger_width_m'],
        collision=any(r['peak_n']>=5 for r in rows),peak_n=max(r['peak_n'] for r in rows),
        held_path_cm=[float(100*np.linalg.norm(err[i])) for i,r in enumerate(rows) if r['targets'][target]['bilateral'] and r['targets'][target]['lift']])
