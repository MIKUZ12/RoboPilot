"""Fixed-rule Oracle State-Adaptive Trajectory Scheduler for frozen V0.5 Val."""

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
import torch

from libero10_val_trace import ValContact
from probe_wan_robomaster_replay import project
from wan_robomaster_spatial import Motion


# Set together before any model-dependent Val rollout. Units are world metres.
RULES = dict(progress_jump=16, reanchor_m=.02, max_m_per_control=.030,
             end_tolerance_m=.04, waypoint_tolerance_m=.035,
             approach_tolerance_m=.045, verify_micro_lift_m=.025,
             release_precontrols=6, close_width_m=.077, contact_controls=3,
             static_contact_controls=6, relative_drift_m=.012, following_motion_m=.003,
             lift_metric_m=.02, drop_controls=5, release_controls=3,
             release_xy_m=.045, release_z_m=.04, release_pad_m=.075,
             failed_grasp_blocks=3, retry_backtrack_controls=16)


@dataclass(frozen=True)
class Stages:
    target: int
    name: str
    start: int
    grasp: int
    carry: int
    release: int
    last_interacting: int
    end: int
    waypoints: tuple[int, ...]

    def visits(self):
        return {'approach':(self.start,self.grasp),
                'grasp':(self.grasp,self.carry),'carry':(self.carry,self.release),
                'release':(self.release,self.end)}


def stages(plan, route_case, alternate=None):
    t, phase, obj = (plan[k] for k in ('target','phase','object'))
    first=np.r_[0,np.flatnonzero(t[:-1]!=t[1:])+1,len(t)]
    records=[]; start=0
    for a,b in zip(first[:-1],first[1:]):
        target=int(t[a])
        if target<0:
            continue   # The transit is included in the next object's approach.
        hits=np.flatnonzero(phase[a:b])+a
        assert hits.size and np.all(np.diff(hits)==1), 'Expected one contiguous planned interaction per object'
        grasp,last=map(int,(hits[0],hits[-1]))
        lift=np.flatnonzero(obj[grasp:last+1,2]-obj[grasp,2]>=RULES['verify_micro_lift_m'])
        natural_carry=grasp+int(lift[0]) if lift.size else min(grasp+10,last)
        release=max(grasp,min(last-RULES['release_precontrols'],last))
        key=()
        if alternate is not None and not records:
            lo,hi=map(int,route_case['carry_span'])
            gap=np.linalg.norm(plan['pad'][lo:hi+1]-alternate['pad'][lo:hi+1],axis=1)
            apex=lo+int(gap.argmax())
            # Keep the reference entrance, point of greatest separation,
            # and exit from the prescribed carry branch before release.
            natural_carry=min(natural_carry,lo)
            release=max(release,hi)
            key=tuple(sorted({lo,apex,hi}))
        carry=min(max(grasp,natural_carry),release)
        records.append(Stages(target,str(plan['names'][target]),int(start),grasp,carry,int(release),
                              last,int(b-1),key))
        start=int(b)
    assert len(records) in (1,2)
    for q in records:
        assert q.start<=q.grasp<=q.carry<=q.release<=q.last_interacting<=q.end
        assert all(q.carry<=k<=q.release for k in q.waypoints)
    return records


class PhysicalEvidence(ValContact):
    """Original public metrics with an extra present-state trace."""

    def measure(self):
        # The observation returned by env.step supplies the real finger qpos.
        pad=self.data.geom_xpos[list(self.pads)].mean(0).copy()
        objs={k:self._pose(k)[0].tolist() for k in self.targets}
        return pad.tolist(),objs

    def execute(self, action):
        obs, done=super().execute(action)
        pad,objs=self.measure()
        self.rows[-1].update(pad_world=pad,object_world=objs,
            finger_width_m=float(np.abs(obs['robot0_gripper_qpos']).sum()))
        return obs,done


def _bilateral(row,name):
    return row['targets'][name]['bilateral']


def stable(rows,name):
    n=RULES['contact_controls']
    if len(rows)<n:
        return False
    suffix=rows[-n:]
    if any(not _bilateral(r,name) or r['finger_width_m']>RULES['close_width_m'] for r in suffix):
        return False
    fingers=np.asarray([r['pad_world'] for r in suffix])
    obj=np.asarray([r['object_world'][name] for r in suffix])
    relative=obj-fingers
    if np.linalg.norm(relative-relative[0],axis=1).max()>RULES['relative_drift_m']:
        return False
    # Use real co-motion in the verification lift/nonstatic grip. Consecutive
    # bilateral contact also permits a stationary but established pinch.
    moved=np.linalg.norm(obj[-1]-obj[0])>=RULES['following_motion_m'] and np.linalg.norm(fingers[-1]-fingers[0])>=RULES['following_motion_m']
    n_static=RULES['static_contact_controls']
    static=len(rows)>=n_static and all(_bilateral(r,name) and r['finger_width_m']<=RULES['close_width_m']
                                     for r in rows[-n_static:])
    return bool(moved or static)


def lost(rows,name):
    n=RULES['drop_controls']
    return len(rows)>=n and all(not _bilateral(r,name) for r in rows[-n:])


def placed(rows,name,contact):
    n=RULES['release_controls']
    indices=[i for i,g in enumerate(contact.goals) if g[1]==name]
    return len(rows)>=n and bool(indices) and all(all(r['goals'][i] for i in indices)
                         and not _bilateral(r,name) for r in rows[-n:])


def near_release(plan, q, pad, xyz):
    ref=plan['object'][q.last_interacting]
    delta=xyz-ref
    pad_gap=float(np.linalg.norm(pad-plan['pad'][q.last_interacting]))
    return bool(np.linalg.norm(delta[:2])<=RULES['release_xy_m'] and abs(delta[2])<=RULES['release_z_m']
                and pad_gap<=RULES['release_pad_m'])


def sealed_geometry(case, plans):
    return [[asdict(q) for q in stages(p,case,plans[1-i] if case['kind']=='path' else None)]
            for i,p in enumerate(plans)]


def build_local(plan, q, stage, start, limit, pad, pos, hand_holds):
    """Interpolate the *original* reference polyline, with a bounded prefix reconnect."""
    arm=plan['pad'][start:limit+1]
    obj=plan['object'][start:limit+1]
    active=plan['phase'][start:limit+1]
    assert len(arm)>0
    gap=float(np.linalg.norm(arm[0]-pad))
    ogap=float(np.linalg.norm(obj[0]-pos))
    speed=RULES['max_m_per_control']
    next_arm=float(np.linalg.norm(arm[1]-arm[0])) if len(arm)>1 else 0.
    needs_speed_bridge=gap>1e-8 and gap+min(speed,next_arm)>speed
    rejoin=gap>RULES['reanchor_m'] or needs_speed_bridge or (hand_holds and ogap>RULES['reanchor_m'])
    seg=np.maximum(np.linalg.norm(np.diff(arm,axis=0),axis=1),np.linalg.norm(np.diff(obj,axis=0),axis=1))
    reference_time=np.r_[0,np.cumsum(np.maximum(1.,seg/speed))]
    length=max(gap,ogap) if hand_holds else gap
    prefix=int(np.ceil(max(2.,1.5*length/speed))) if rejoin else 0
    t=np.arange(1.,17.)
    u=np.clip(t-prefix,0.,reference_time[-1])
    arms=np.stack([np.interp(u,reference_time,arm[:,k]) for k in range(3)],axis=1)
    objs=np.stack([np.interp(u,reference_time,obj[:,k]) for k in range(3)],axis=1)
    indices=np.searchsorted(reference_time,u,side='left').clip(0,len(arm)-1)
    interacting=active[indices].copy()
    if prefix:
        is_prefix=t<=prefix
        fraction=np.clip(t[is_prefix]/prefix,0,1)
        smooth=(fraction*fraction*(3.-2.*fraction))[:,None]
        arms[is_prefix]=pad+smooth*(arm[0]-pad)
        if hand_holds:
            objs[is_prefix]=pos+smooth*(obj[0]-pos)
        else:
            objs[is_prefix]=obj[0]
        interacting[is_prefix]=hand_holds and stage in ('carry','release')
    if stage=='approach':
        interacting[:]=False
    # The fixed reference may intentionally be noninteraction during release.
    assert np.linalg.norm(np.diff(arms,axis=0),axis=1).max(initial=0)<=speed+1e-9
    assert np.linalg.norm(arms[0]-pad)<=speed+1e-9
    return arms,objs,interacting,indices+start,gap,ogap,prefix


class Scheduler:
    def __init__(self, case, plan, alternate):
        self.plan=plan
        self.segments=stages(plan,case,alternate)
        self.object_index=0
        self.stage='approach'
        self.progress=self.segments[0].start
        self.contacts=None
        self.blocks=[]
        self.events=[]
        self.grasp_wait=0
        self.visited=set()
        self.retry_counts=Counter()
        self.active_since=0
        self.successful_objects=set()

    def attach(self,contact):
        self.contacts=contact

    def transition(self,t,stage,why):
        q=self.segments[self.object_index]
        self.events.append(dict(t=t,target=q.name,previous=self.stage,next=stage,reason=why))
        self.stage=stage
        self.progress=q.visits()[stage][0]
        if stage in ('approach','grasp'):
            self.grasp_wait=0
        if stage=='approach':
            self.active_since=t

    def retry(self,t,why):
        q=self.segments[self.object_index]
        self.retry_counts[(q.name,self.stage,why)]+=1
        self.transition(t,'approach',why)
        self.progress=max(q.start,q.grasp-RULES['retry_backtrack_controls'])
        self.visited.clear()

    def observe(self,t,pad,objects):
        q=self.segments[self.object_index]
        trace=self.contacts.rows
        rows=trace[self.active_since:]
        xyz=objects[q.name]
        grip=stable(rows,q.name)
        if self.stage=='approach':
            if np.linalg.norm(pad-self.plan['pad'][q.grasp])<=RULES['approach_tolerance_m']:
                # Complete the mandatory pre-contact trajectory first.
                if self.progress>=max(q.start,q.grasp-RULES['progress_jump']):
                    self.transition(t,'grasp','at reference grasp entry')
        elif self.stage=='grasp':
            if grip:
                self.transition(t,'carry','verified stable physical grip')
            elif self.progress>=max(q.grasp,q.carry-RULES['progress_jump']):
                self.grasp_wait+=1
                if self.grasp_wait>=RULES['failed_grasp_blocks']:
                    self.retry(t,'grasp unverified; condition-only retry')
        elif self.stage=='carry':
            if lost(rows,q.name):
                self.retry(t,'physical contact lost during carry')
            elif near_release(self.plan,q,pad,xyz) and all(k in self.visited for k in q.waypoints):
                if self.progress>=max(q.carry,q.release-RULES['progress_jump']):
                    self.transition(t,'release','object and hand in reference release neighbourhood')
        elif self.stage=='release':
            if placed(rows,q.name,self.contacts):
                self.successful_objects.add(q.name)
            if q.name in self.successful_objects:
                # Finish the original release / retreat segment before switching.
                if (self.progress>=max(q.release,q.end-RULES['progress_jump'])
                    and np.linalg.norm(pad-self.plan['pad'][q.end])<=RULES['end_tolerance_m']
                    and self.object_index+1<len(self.segments)):
                    self.object_index+=1
                    self.visited.clear()
                    self.transition(t,'approach','prior object is released and goal verified')
            elif lost(rows,q.name):
                self.retry(t,'release zone did not satisfy object goal')

    def matching_limit(self,q,pad):
        lo,hi=q.visits()[self.stage]
        assert lo<=self.progress<=hi
        if self.stage!='carry':
            return hi
        remaining=[k for k in q.waypoints if k not in self.visited]
        if remaining:
            first=remaining[0]
            if (self.progress>=max(lo,first-RULES['progress_jump'])
                and np.linalg.norm(pad-self.plan['pad'][first])<=RULES['waypoint_tolerance_m']):
                self.progress=first
                self.visited.add(first)
                remaining=remaining[1:]
        return remaining[0] if remaining else hi

    def condition(self,model,geom,plan,t,cal):
        assert len(self.contacts.rows)==t
        pad,xyz,packed,_,_=geom.read()
        objects=dict(zip(geom.names,xyz,strict=True))
        prior_progress=self.progress
        self.observe(t,pad,objects)
        q=self.segments[self.object_index]
        base=self.progress
        lim=self.matching_limit(q,pad)
        end=min(lim,base+RULES['progress_jump'])
        # This forward search is world-space. It stays within the current
        # phase and never moves beyond the first pending mandated waypoint.
        candidates=np.arange(self.progress,end+1)
        distances=np.linalg.norm(self.plan['pad'][candidates]-pad,axis=1)
        self.progress=int(candidates[int(distances.argmin())])
        hand_holds=(stable(self.contacts.rows[self.active_since:],q.name) or (
            self.stage in ('carry','release') and not lost(self.contacts.rows[self.active_since:],q.name)))
        arm,obj,phase,ids,gap,ogap,prefix=build_local(plan,q,self.stage,self.progress,lim,
                                                   pad,objects[q.name],hand_holds)
        mask=np.unpackbits(packed[[0,geom.names.index(q.name)+1]],axis=-1,count=128).astype(bool)
        arm_uv=project(arm,cal); object_uv=project(obj,cal)
        self.blocks.append(dict(t=t,target=q.name,stage=self.stage,ref_begin=self.progress,ref_limit=lim,
            previous_anchor=prior_progress,nominal_source_indices=ids.tolist(),phase=phase.tolist(),
            actual_pad=pad.tolist(),actual_object=objects[q.name].tolist(),padded_reference_end=bool(ids[-1]==lim),
            reconnect_pad_m=gap,reconnect_object_m=ogap,reconnect_controls=min(16,prefix),
            arm_world=arm.tolist(),object_world=obj.tolist(),arm_uv=arm_uv.tolist(),object_uv=object_uv.tolist(),
            mask_pixels=mask.sum(axis=(1,2)).tolist(),holding_at_chunk=bool(hand_holds),
            visited_carry_waypoints=sorted(self.visited)))
        dev=model.device
        return Motion(torch.as_tensor(mask,device=dev)[None],
                      torch.as_tensor(arm_uv,dtype=torch.float32,device=dev)[None],
                      torch.as_tensor(object_uv,dtype=torch.float32,device=dev)[None],
                      torch.as_tensor(phase,device=dev)[None]),arm_uv

    def output(self):
        return dict(blocks=self.blocks,transitions=self.events,
                    retries=[[list(k),v] for k,v in sorted(self.retry_counts.items())],
                    phase_jump_violations=sum((e['next']=='carry' and e['reason']!='verified stable physical grip') or
                       (e['next']=='release' and e['reason']!='object and hand in reference release neighbourhood')
                       for e in self.events))
