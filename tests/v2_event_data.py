"""Build V2-Event Phase 1 from the registered, locked Canonical Train catalog."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from v2_expert_cf_audit import obstacles
from wan_v2_event_contract import LENGTHS, RESYNC_OBSERVATION, condition_path, in_bounds, project_expanded
from wan_v2_operations import operations
from wan_v2_train_geometry import INDEX, pad_positions, xml_camera


ROOT = INDEX.parents[1]
OLD = ROOT / 'wan-v2-expert-only-8000-Q1VtL03S' / 'train_operations.jsonl'
VERSION = 'v2-event-phase1-train-v1'
NAMES = ('Approach', 'Alignment', 'Grasp', 'Lift', 'Transport', 'Place Alignment', 'Release', 'Handoff')
PRIORITY = ('Release', 'Grasp', 'Handoff', 'Lift', 'Place Alignment', 'Transport', 'Alignment', 'Approach')
BITS = {name: 1 << i for i, name in enumerate(NAMES)}
ADMIT = ('successful_operation', 'valid_motion')
REGISTRATION_LIMITS = np.array([1., .35, 1., 1., 1., .02, .02])
RGB_VIEWS = ('agentview_rgb', 'eye_in_hand_rgb')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def blocks(state):
    return np.flatnonzero(np.diff(np.r_[False, state, False])).reshape(-1, 2)


def consecutive(values, start, end):
    """Earliest observation confirming three consecutive actual observations."""
    return next((t for t in range(max(start + 2, 2), end + 1) if values[t-2:t+1].all()), None)


def event(kind, t, obj=None, command=None, **extra):
    return dict(event=kind, t=int(t), object=obj, command=None if command is None else int(command), **extra)


def identify(actions, q, arm, xyz, held, touched, names, native):
    cmd = np.sign(actions[:, -1])
    n = len(cmd)
    width = np.abs(q[:, 6:]).sum(axis=-1)
    events = []
    starts = np.r_[0, np.flatnonzero(np.diff(cmd)) + 1]
    for c, stop in zip(starts, np.r_[starts[1:], n], strict=True):
        if cmd[c] > 0:
            candidates = []
            for j, name in enumerate(names):
                if held[c, j] and held[c:min(stop+1, c+3), j].all() and width[c] <= .077:
                    candidates.append((int(c), j, 'carried_at_run_start'))
                    continue
                relative = xyz[:, j] - arm
                # Width can already be partially closed, but true closing response is required for a new grasp.
                for t in range(c+3, stop+1):
                    if (held[t-2:t+1, j].all() and width[t-2:t+1].max() <= .077
                            and width[c] - width[t-2:t+1].min() >= .001
                            and np.linalg.norm(relative[t-2:t+1]-relative[t], axis=-1).max() <= .012):
                        candidates.append((t, j, 'closed_width_and_bilateral3'))
                        break
            if candidates:
                t, j, evidence = min(candidates)
                name = names[j]
                if t != c:
                    events.append(event('GRASP_COMPLETE', t, name, c, evidence=evidence,
                                        finger_width_m=float(width[t]), object_height_at_hold_m=float(xyz[t,j,2])))
                for k in range(t+3, stop+1):
                    if (not held[k-2:k+1, j].any() and held[k-3, j]
                            and (xyz[k-3,j,2]-xyz[k,j,2] >= .02
                                 or np.linalg.norm((xyz[k,j]-arm[k])-(xyz[k-3,j]-arm[k-3])) >= .03)):
                        events.append(event('DROP', k, name, c, evidence='three_no_bilateral_plus_fall_or_slip'))
                        break
            elif stop < n and cmd[stop] < 0:
                # Failed attempt ends on the first sustained open-width response after the OPEN command.
                end_open = next((int(x) for x in starts if x > stop), n)
                reopened = consecutive((width-width[stop] >= .002) & ~held.any(axis=1), stop+1, end_open)
                if reopened is not None:
                    near = np.linalg.norm(xyz[c+1:stop+1]-arm[c+1:stop+1,None], axis=-1).min(axis=0)
                    order = np.argsort(near)
                    obj = names[order[0]] if near[order[0]] <= .06 and (len(order)==1 or near[order[1]]-near[order[0]] >= .01) else None
                    partly_held = bool(held[c+1:stop+1].any())
                    kind = 'UNVERIFIED_GRASP' if partly_held else 'FAILED_GRASP'
                    events.append(event(kind, reopened, obj, c, open_command=int(stop),
                                        evidence='verified_reopen_after_close_without_verified_stable_grasp'))
        elif cmd[c] < 0 and (c > 0 or held[0].any()):
            recent = np.flatnonzero(held[max(0,c-8):c+1].any(axis=0))
            if len(recent) == 1:
                j = recent[0]
                confirm = consecutive((~held[:, j]) & (~touched[:, j]) & (width-width[c] >= .002), c+1, stop)
                if confirm is not None:
                    name = names[j]
                    goal = None
                    native_t = None
                    if native:
                        wants = [i for i,g in enumerate(native['goals']) if len(g)>1 and g[1]==name]
                        checks = [(t, native['release_probe_states'].get(str(t))) for t in range(confirm,min(stop,confirm+8)+1)]
                        known = [(t,s) for t,s in checks if s is not None and wants]
                        hits = [t for t,s in known if all(s[i] for i in wants)]
                        if known:
                            goal = bool(hits)
                            native_t = hits[0] if hits else None
                    events.append(event('RELEASE_COMPLETE', confirm, name, c, width_m=float(width[confirm]),
                                        goal_verified=goal, goal_frame=native_t,
                                        evidence='open_width_and_no_bilateral_or_target_contact3'))
    final_status = None if native is None else native['terminal_verified_success']
    final_held = np.flatnonzero(held[max(0,n-2):n+1].all(axis=0))
    if final_status is True:
        if len(final_held) == 1 and cmd[-1] > 0:
            j = final_held[0]
            target_goal = any(len(g) > 1 and g[1] == names[j] for g in native['goals'])
            if target_goal:
                events.append(event('GOAL_COMPLETE_HELD', n, names[j],
                                    evidence='positive_logged_terminal_and_restored_native_success'))
        elif not held[n].any():
            goal_objects = {g[1] for g in native['goals'] if len(g)>1 and g[1] in names}
            goal = next(iter(goal_objects)) if len(goal_objects)==1 else None
            events.append(event('GOAL_COMPLETE_FREE', n, goal,
                                evidence='positive_logged_terminal_and_restored_native_success'))
    if not any(x['t']==n and x['event'].startswith('GOAL_COMPLETE') for x in events):
        events.append(event('TRUNCATED', n, evidence='record_boundary_without_aligned_verified_success',
                            task_success=final_status))
    return sorted(events, key=lambda x:x['t'])


def movement(arm, rotation):
    delta = np.diff(arm, axis=0)
    speed = np.linalg.norm(delta, axis=1)
    dist = float(speed.sum())
    net = float(np.linalg.norm(arm[-1]-arm[0]))
    directions = delta / np.maximum(speed[:,None], 1e-9)
    reversals = int(((speed[:-1] >= .001) & (speed[1:] >= .001)
                     & (np.sum(directions[:-1]*directions[1:], axis=1) < -.5)).sum())
    return dict(net_m=net, arc_m=dist, directness=net/dist if dist>1e-8 else None, reversals=reversals,
                reverse_fraction=reversals/max(len(speed)-1,1),
                speed_jump_m=float(np.abs(np.diff(speed)).max(initial=0)),
                attitude_change_rad=float(rotation.sum()), attitude_peak_rad=float(rotation.max(initial=0)))


def segment(events, actions, held, touched, xyz, arm, names, expected, source):
    cmd = np.sign(actions[:, -1])
    n = len(cmd)
    operations = []
    cursor = 0
    recovery_start = None
    first_release_after = set()
    active = names[int(np.argmax(held[0]))] if held[0].sum()==1 else None

    def add(s,e,kind,obj,quality,reason,ev=None, **details):
        if e <= s:
            return
        operations.append(dict(start=int(s), end=int(e), operation=kind, object=obj,
                               terminal='CLOSE' if cmd[e-1]>0 else 'OPEN' if cmd[e-1]<0 else None,
                               quality=quality, basis=reason, event=ev, after_release=s in first_release_after,
                               **details))

    def local_motion(s, e, label):
        if e-s < 4:
            add(s,e,'UNRESOLVED',active,'unknown',label)
            return
        free = ~held.any(axis=1) & ~touched.any(axis=1)
        motion = np.r_[cmd, cmd[-1]]
        states = [(None, free)]
        for j,name in enumerate(names):
            if expected in (None,name):
                states.append((name, held[:,j] & (held.sum(axis=1)==1) & (motion>0)))
        proposals = []
        for obj, eligible in states:
            for a,b in blocks(eligible[s:e+1]):
                start,stop = int(s+a),int(s+b-1)
                if stop-start < 4 or not np.all(cmd[start:stop]==cmd[start]) or cmd[start]==0:
                    continue
                if np.linalg.norm(arm[stop]-arm[start]) < .01:
                    continue
                if obj is not None and np.linalg.norm(xyz[stop,names.index(obj)]-xyz[start,names.index(obj)]) < .005:
                    continue
                proposals.append((start,stop,obj))
        proposals.sort(key=lambda x:x[0])
        remaining = s
        for start,stop,obj in proposals:
            if start < remaining:
                continue
            add(remaining,start,'UNRESOLVED',active,'unknown',label)
            add(start,stop,'MOVE',obj,'valid_motion','continuous_local_hold' if obj else 'free_space_motion',
                task_success=None)
            remaining=stop
        add(remaining,e,'UNRESOLVED',active,'unknown',label)

    for ev in events:
        t, name, typ = ev['t'], ev['object'], ev['event']
        if t < cursor:
            continue
        if typ == 'GRASP_COMPLETE':
            if active is not None and active != name:
                add(cursor,t,'PICK',name,'failed_operation','conflicting_or_wrong_object',ev)
            else:
                ok = expected is None or name==expected
                add(cursor,t,'PICK',name,'successful_operation' if ok else 'failed_operation',
                    'stable_grip_without_lift_gate' if ok else 'wrong_branch_target',ev,
                    previous_failure_end=recovery_start, task_success=None)
                if recovery_start is not None and ok:
                    add(recovery_start,t,'RECOVERY',name,'verified_recovery','regrasp_verified',ev,
                        auxiliary=True, task_success=None)
            cursor,active,recovery_start=t,name,None
        elif typ in ('FAILED_GRASP','UNVERIFIED_GRASP','DROP'):
            add(cursor,t,'PLACE' if active else 'PICK',active or name,
                'unknown' if typ=='UNVERIFIED_GRASP' else 'failed_operation',typ,ev,task_success=None)
            cursor,active,recovery_start=t,None,t
        elif typ == 'RELEASE_COMPLETE':
            j = names.index(name)
            carry_end = ev['command']
            held_ok = bool(held[cursor:carry_end+1,j].all()) if carry_end>=cursor else False
            matched = active == name and expected in (None,name)
            # Expert contact can flicker. A verified state-space release plus native goal is the positive evidence.
            if matched and ev['goal_verified'] is True and (source=='expert' or held_ok):
                add(cursor,t,'PLACE',name,'successful_operation','physical_release_and_object_goal',ev,
                    task_success=None, continuous_held_to_open=held_ok)
            elif source=='cf' and matched and carry_end>cursor:
                local_motion(cursor,carry_end,'full_place_not_qualified')
                verified_failure=ev['goal_verified'] is False
                add(carry_end,t,'PLACE',name,'failed_operation' if verified_failure else 'unknown',
                    'native_placement_predicate_failed' if verified_failure else 'release_goal_or_continuity_unverified',
                    ev,task_success=None,continuous_held_to_open=held_ok)
            else:
                status = 'failed_operation' if ev['goal_verified'] is False or (active is not None and not matched) else 'unknown'
                add(cursor,t,'PLACE',name,status,'release_goal_unverified_or_target_mismatch',ev,
                    task_success=None, continuous_held_to_open=held_ok)
            cursor,active,recovery_start=t,None,None
            first_release_after.add(t)
        elif typ == 'GOAL_COMPLETE_HELD' and active==name:
            add(cursor,t,'PLACE',name,'successful_operation','verified_terminal_goal_while_still_held',ev,
                task_success=True)
            cursor=t
        elif typ == 'GOAL_COMPLETE_FREE':
            # No pending grip change or failed boundary may be reclassified by the terminal signal.
            if t>cursor and np.all(cmd[cursor:t]==cmd[t-1]) and not held[cursor:t+1].any():
                add(cursor,t,'MOVE',name,'successful_operation','verified_terminal_free_goal',ev,task_success=True)
                cursor=t
        elif typ == 'TRUNCATED':
            if t>cursor and np.all(cmd[cursor:t]==cmd[t-1]):
                local_motion(cursor,t,'record_boundary_without_a_verified_operation')
            else:
                add(cursor,t,'PICK' if active is None else 'PLACE',active,'unknown','TRUNCATED',ev)
            cursor=t
    if cursor < n:
        add(cursor,n,'UNRESOLVED',active,'unknown','remaining_supervision_without_event')
    base = [r for r in operations if not r.get('auxiliary')]
    if base:
        assert base[0]['start']==0 and base[-1]['end']==n
        assert all(a['end']==b['start'] for a,b in zip(base,base[1:]))
    return operations


def window_tags(op,t,e,arm,xyz,held,touched,names,actions,events):
    start = set()
    future = set()
    obj = op.get('object')
    j = names.index(obj) if obj in names else None
    if op['after_release'] and t-op['start'] <= 8 and not held[t].any():
        start.add('Handoff')
    if any(x['event']=='RELEASE_COMPLETE' and t < x['t'] < e
           and not held[x['t']+1].any()
           and np.linalg.norm(arm[x['t']+1]-arm[x['t']]) >= .001 for x in events):
        future.add('Handoff')
    if j is None:
        return start, future
    distance = np.linalg.norm(xyz[t:e+1,j]-arm[t:e+1], axis=1)
    h = held[t:e+1,j]
    closing = actions[t:e,-1] > 0
    open_state = actions[max(0,t-1),-1] < 0
    grasp = [x for x in events if x['object']==obj and x['event']=='GRASP_COMPLETE']
    release = [x for x in events if x['object']==obj and x['event']=='RELEASE_COMPLETE']
    if op['operation']=='PICK' and not h[0]:
        start.add('Approach' if distance[0] > .06 else 'Alignment')
    if op['operation']=='PICK' and ((distance[1:]<=.06) & ~h[1:]).any():
        future.add('Alignment')
    if op['operation']=='PICK' and ((distance[1:]>.06) & ~h[1:]).any():
        future.add('Approach')
    if not h[0] and not open_state and distance[0]<=.06:
        start.add('Grasp')
    if any(t<x['t']<=e or t<=x['command']<e for x in grasp):
        future.add('Grasp')
    if any(x['command'] < t <= x['t'] for x in release):
        start.add('Release')
    if any(t<x['t']<=e or t<=x['command']<e for x in release):
        future.add('Release')
    prior_hold = next((x for x in reversed(grasp) if x['t']<=t), None)
    if h[0] and prior_hold is not None and xyz[t,j,2]-prior_hold['object_height_at_hold_m'] < .02:
        start.add('Lift')
    if t>=3 and held[t-3:t+1,j].all() and np.linalg.norm(xyz[t,j,:2]-xyz[t-3,j,:2])>=.01:
        start.add('Transport')
    for a,b in blocks(h):
        p = xyz[t+a:t+b,j]
        if len(p)<2:
            continue
        offset = p - p[0]
        previous = [x for x in grasp if x['t']<=t+a]
        height = previous[-1]['object_height_at_hold_m'] if previous else xyz[t+a,j,2]
        if offset[:,2].max()>=.004 and p[0,2]-height < .02:
            future.add('Lift')
        if len(p)>=4 and np.linalg.norm(offset[:, :2], axis=1).max()>=.01:
            future.add('Transport')
    pending = next((x for x in release if t<=x['command']<=op['end']),None)
    if pending is not None and (h & (np.linalg.norm(arm[t:e+1]-arm[pending['command']],axis=1)<=.05)).any():
        if h[0] and np.linalg.norm(arm[t]-arm[pending['command']])<=.05:
            start.add('Place Alignment')
        if (np.diff(arm[t:e+1,2])<-.001).any() or pending['command']<=e:
            future.add('Place Alignment')
    return start, future


def frame_contract(f,r):
    n = len(f['proprio'])
    assert n==r['frames'] and f['actions'].shape==(n-1,7)
    a=f['actions'][:]
    if r['source']=='expert':
        with h5py.File(r['raw'],'r') as raw:
            demo=raw[f"data/demo_{r['episode']}"]
            a_raw = demo['actions'][1:n]
            assert a_raw.shape==a.shape
            raw_action_ok=(a_raw==a).all(axis=1) & np.isfinite(a).all(axis=1)
            assert all(demo['obs'][k].shape[0]>=n and demo['obs'][k].shape[1:]==(128,128,3) for k in RGB_VIEWS)
            xml = demo.attrs['model_file']
            assert sha256(xml.encode()).hexdigest()==f['raw_xml_sha256'].asstr()[()]
        if r.get('observation_contract') == RESYNC_OBSERVATION:
            assert json.loads(f.attrs['provenance'])['observation_contract']==RESYNC_OBSERVATION
            assert all(f[v].shape==(n,128,128,3) and f[v].dtype==np.uint8 for v in RGB_VIEWS)
            assert np.array_equal(f['frame_index'][:],np.arange(n))
            assert np.array_equal(f['archive_state_index'][:],np.arange(1,n+1))
            assert np.array_equal(f['archive_action_index'][:],np.arange(1,n))
            assert np.allclose(f['timestamp'][:],np.arange(n)*.05,rtol=0,atol=1e-7)
            cam = (f['camera_position'][0,0], f['camera_rotation'][0,0], f['camera_fovy'][0])
            measured_pass=f['frame_ok'][:]
            assert measured_pass.all() and raw_action_ok.all()
            return cam, measured_pass, raw_action_ok, np.zeros((n,10),bool)
        cam = xml_camera(xml)
        err = f['registration_errors'][:]
        known = np.isfinite(err).all(axis=1)
        measured_pass = known & (err<=REGISTRATION_LIMITS).all(axis=1)
        assert np.array_equal(measured_pass,f['frame_ok'][:])
        registration = np.column_stack((~known, (err[:,:3]>REGISTRATION_LIMITS[:3]).any(1),
                                        (err[:,3:]>REGISTRATION_LIMITS[3:]).any(1),
                                        *(err[:,i]>REGISTRATION_LIMITS[i] for i in range(7))))
    else:
        cam = (f['camera_position'][0,0], f['camera_rotation'][0,0], f['camera_fovy'][0])
        assert n==129 and all(f[k].shape==(n,128,128,3) for k in RGB_VIEWS)
        assert np.array_equal(f['frame_index'][:],np.arange(n))
        assert np.allclose(f['camera_position'][:,0],cam[0],atol=1e-9) and np.allclose(f['camera_rotation'][:,0],cam[1],atol=1e-9)
        assert (np.diff(f['timestamp'][:])>0).all()
        measured_pass = np.ones(n,bool)
        registration = np.zeros((n,10),bool)
        raw_action_ok = np.isfinite(a).all(axis=1)
    return cam, measured_pass, raw_action_ok, registration


def start_fingerprint(f):
    h=sha256()
    for k in ('sim_integration_state','proprio','agentview_rgb','eye_in_hand_rgb','camera_position',
              'camera_rotation','grip_servo_target','grip_servo_size','site_rgba'):
        h.update(np.ascontiguousarray(f[k][0]).tobytes())
    for k in sorted(k for k in f if k.startswith('osc_')):
        h.update(np.ascontiguousarray(f[k][0]).tobytes())
    return h.hexdigest()


def per_episode(item):
    idx,r,old_expected,native,*history=item
    legacy=history[0] if history else r
    with h5py.File(r['path'],'r') as f:
        meta=json.loads(f.attrs['provenance'])
        assert all(meta[k]==r[k] for k in ('task','episode','source'))
        if r['source']=='cf':
            assert meta['fork_hash']==r['fork_hash'] and meta['context']['context_id']==r['context']
        old_spans=[]
        if history:
            assert r.get('observation_contract')==RESYNC_OBSERVATION and legacy['source']=='expert'
            with h5py.File(legacy['path'],'r') as old_file:
                old=list(operations(old_file,legacy,audit=old_spans))
                _,legacy_registered,_,legacy_registration=frame_contract(old_file,legacy)
        else:
            old = list(operations(f,r,audit=old_spans))
        assert [o | {'row':idx} for o in old]==old_expected, (idx,r['episode'])
        cam, registered, valid_actions, registration = frame_contract(f,r)
        q=f['proprio'][:]
        a=f['actions'][:]
        names=f['names'].asstr()[:].tolist()
        arm=f['arm_xyz'][:]
        xyz=f['objects'][:]
        held=f['held'][:]
        touched=f['touched'][:]
        uv,path_ok=project_expanded(arm,*cam)
        kp,kp_ok=project_expanded(pad_positions(q),*cam)
        unsafe, collision_error = (obstacles(r['path'],f,names) if r['source']=='cf' else (None,None))
        fingerprint = start_fingerprint(f) if r['source']=='cf' else None
    if not history:
        legacy_registered, legacy_registration=registered, registration
    old_known={w[0] for w in legacy['windows']}
    reconstructed={t for t in range(len(a)-15) if registered[t:t+17].all()}
    assert {w[0] for w in r['windows']}==reconstructed
    events=identify(a,q,arm,xyz,held,touched,names,native)
    new=segment(events,a,held,touched,xyz,arm,names,r.get('object_name'),r['source'])
    orientations=Rotation.from_rotvec(q[:,3:6])
    rot=(orientations[:-1].inv()*orientations[1:]).magnitude()
    common=dict(row=idx,source=r['source'],task=r['task'],episode=r['episode'],fork_hash=r.get('fork_hash'),
                context=r.get('context'))
    old_set={t for o in old for t in o['starts']}
    old_label={'Pick':'PICK','Place':'PLACE','Free Motion':'MOVE','Recovery':'RECOVERY'}
    old_meta={t:(old_label[o['operation']],o['target'],o['grip']) for o in old for t in o['starts']}
    release_indices = {x['t'] for x in events if x['event']=='RELEASE_COMPLETE'}
    old_events = []
    old_carry_8=0
    for o in old:
        kind=old_label[o['operation']]
        op = dict(operation=kind,object=o['target'],start=o['start'],end=o['end'],
                  after_release=o['start'] in release_indices)
        for t in o['starts']:
            start, future = window_tags(op,t,t+16,arm,xyz,held,touched,names,a,events)
            old_events.append((o['start'],t,o['target'],kind,sum(BITS[k] for k in start),sum(BITS[k] for k in future)))
            if r['source']=='cf':
                ids=range(len(names)) if o['object_id'] is None else [o['object_id']]
                old_carry_8 += any(held[v:v+8,j].all() and np.linalg.norm(xyz[v+7,j,:2]-xyz[v,j,:2])>=.02
                                   for j in ids for v in range(t,t+10))
    rejected=[]
    for o in old_spans:
        for t in range(o['start'],o['end']-15):
            if t not in old_known:
                fs=legacy_registration[t:t+17].any(axis=0)
                why='nonfinite_registration' if fs[0] else 'state_and_rgb' if fs[1] and fs[2] else 'state_only' if fs[1] else 'rgb_only'
                rejected.append(dict(common,object=o['target'],operation=o['operation'], old_start=o['start'],
                                     t=t,reason=why,frame_flags=list(map(int,fs[3:])),
                                     action_aligned=bool(valid_actions[t:t+16].all()),
                                     violating_frames=(np.flatnonzero(~legacy_registered[t:t+17])+t).tolist(),
                                     restored=bool(history and registered[t:t+17].all() and valid_actions[t:t+16].all())))
    parts = {'resegmented_strict':set(), 'canonical_strict':set(), 'expanded':set()}
    align_ok = np.isfinite(q).all(axis=1) & registered
    pairs = []
    op_quality=[]
    window_quality=[]
    for i,o in enumerate(new):
        s,e=o['start'],o['end']
        j=names.index(o['object']) if o['object'] in names else None
        motion=movement(arm[s:e+1],rot[s:e])
        known_contact=unsafe is not None
        hit=bool(unsafe[s:e+1].any()) if known_contact else None
        o.update(common)
        o.update(id=f'{idx}:{i}', real_steps=e-s, motion=motion, obstacle_contact_20hz=hit, collision_force=None,
                 terminal_obs_registered=bool(registered[e]),
                 held_fraction=None if j is None else float(held[s:e+1,j].mean()),
                 held_at_start=None if j is None else bool(held[s,j]),
                 held_at_end=None if j is None else bool(held[e,j]),
                 path=None, coordinate_contract='v2-event-expanded')
        if o['quality'] in ADMIT and r['source']=='cf':
            if hit:
                o['quality']='unknown'
                o['screen']='observed_non_task_contact_review'
            elif not known_contact:
                o['quality']='unknown'
                o['screen']='contact_record_unknown'
            elif (np.abs(a[s:e,6])<1e-6).any() or np.count_nonzero(np.diff(np.sign(a[s:e,6])))>1:
                o['quality']='unknown'
                o['screen']='ambiguous_or_repeated_command_switches'
        geom_valid=np.isfinite(uv[s:e+1]).all()
        strict=bool(in_bounds(uv[s:e+1],0,127).all())
        expanded=bool(path_ok[s:e+1].all())
        if geom_valid:
            u=uv[s:e+1]
            o['max_out_px']=float(np.maximum.reduce((np.zeros_like(u),-u,u-127)).max())
        o['path_gate']='within_old_image' if strict else 'within_expansion' if expanded else 'outside_expansion' if geom_valid else 'invalid_projection'
        if expanded:
            feat=condition_path(uv[s:e+1])
            o['path']=(feat[:,:2]*127).tolist()
        sources = defaultdict(list)
        count = Counter()
        if e-s >= 4 and o['terminal'] is not None:
            for t in range(s,e):
                left = e-t
                duration = min(16,left)
                end=t+duration
                possible = bool(align_ok[t:end+1].all() and valid_actions[t:end].all())
                if duration not in LENGTHS:
                    count[f'unsupported_length_{duration}']+=1
                    continue
                if not possible:
                    count['registration_or_action']+=1
                if o['quality'] not in ADMIT:
                    count['not_qualified_operation']+=1
                if not expanded:
                    count['path']+=1
                if duration==16 and o['quality'] in ADMIT:
                    if strict and t in old_known:
                        parts['resegmented_strict'].add(t)
                    if strict and possible:
                        parts['canonical_strict'].add(t)
                    if expanded and possible:
                        parts['expanded'].add(t)
                admit=possible and expanded and o['quality'] in ADMIT
                tags, future=window_tags(o,t,end,arm,xyz,held,touched,names,a,events)
                label=next((tag for tag in PRIORITY if tag in tags or tag in future),'Other')
                m=movement(arm[t:end+1],rot[t:end])
                window_quality.append((o['id'],t,duration,int(admit),label,sum(BITS[k] for k in tags),
                                       sum(BITS[k] for k in future),int(possible),int(expanded),
                                       None if j is None else float(held[t:end+1,j].mean()),
                                       None if j is None else int(held[t,j]),None if j is None else int(held[end,j]),
                                       None if unsafe is None else int(unsafe[t:end+1].any()),
                                       int(np.count_nonzero(np.diff(np.sign(a[t:end,6])))),
                                       int(np.any(np.abs(a[t:end,6])<1e-6)),*m.values()))
                if admit:
                    sources[duration].append((t,label,sum(BITS[k] for k in tags),sum(BITS[k] for k in future)))
        o['full_windows']=sources[16]
        o['tail_candidates']={str(l):sources[l] for l in (4,8,12)}
        o['unadmitted_counts']=dict(count)
        o['quality_signals']=dict(command_switches=int(np.count_nonzero(np.diff(np.sign(a[s:e,6])))),
                                  ambiguous_commands=int((np.abs(a[s:e,6])<1e-6).sum()),
                                  contained_drop=any(x['event']=='DROP' and s<x['t']<=e for x in events))
        op_quality.append(o)
        if r['source']=='cf' and s==0 and o['full_windows'] and o['full_windows'][0][0]==0:
            pairs.append(dict(common, id=o['id'],object=o['object'],terminal=o['terminal'],basis=o['basis'],
                              first_state_fingerprint=fingerprint,
                              actual_xyz=arm[:17].tolist(),actual_uv=uv[:17].tolist()))
    comparisons = {}
    previous=old_set
    for name, values in parts.items():
        comparisons[name]=dict(count=len(values),gained=len(values-previous),lost=len(previous-values))
        previous=values
    labels={t:(o['operation'],o['object'],o['terminal']) for o in new for t,*_ in o['full_windows']}
    if history:
        for op in op_quality:
            op['observation_contract']=RESYNC_OBSERVATION
    return dict(common, episode=r['episode'], events=events, operations=op_quality, pairs=pairs, old_events=old_events,
                old_spans=old_spans, old_carry_8=old_carry_8, rejected=rejected, metrics=window_quality,
                comparison=comparisons, old_missing=sorted(old_set-parts['expanded']),
                new_full=sorted(parts['expanded']-old_set),
                changed_label=sum(v!=old_meta[t] for t,v in labels.items() if t in old_meta),
                contact_error=collision_error,
                aligned_annotations=int(registered.sum()), action_mismatches=int((~valid_actions).sum()),
                geometry_valid_frames=int(kp_ok.all(axis=1).sum()),
                geometry_outside_original=int((kp_ok & ~in_bounds(kp,0,127)).sum()))


WINDOW_COLUMNS=('operation_id','t','valid_length','passes_data_gate','primary_event','start_mask','future_mask',
                'frame_action_aligned','path_admitted','held_fraction','held_start','held_end','contact_20hz',
                'grip_switches','ambiguous_gripper','net_m','arc_m','directness','reversals','reverse_fraction',
                'speed_jump_m','attitude_change_rad','attitude_peak_rad')


def stream_index(out, catalog, job_list):
    with (out/'operations.jsonl').open('w') as olog, (out/'episode_audit.jsonl').open('w') as elog, \
         gzip.open(out/'window_quality.csv.gz','wt', newline='') as wfile, open(out/'old_canonical_rejections.csv','w',newline='') as rfile:
        ws=csv.writer(wfile)
        ws.writerow(WINDOW_COLUMNS)
        reasons=('source','task','episode','row','object','operation','old_start','t','reason',
                 'frame_flags','action_aligned','violating_frames','restored','fork_hash','context')
        rw=csv.DictWriter(rfile,reasons)
        rw.writeheader()
        for i in range(0,len(job_list),32):
            for ep in catalog.map(per_episode,job_list[i:i+32]):
                for op in ep.pop('operations'):
                    olog.write(json.dumps(op,allow_nan=False)+'\n')
                ws.writerows(ep.pop('metrics'))
                rw.writerows(ep.pop('rejected'))
                elog.write(json.dumps(ep,allow_nan=False)+'\n')
            if i%320==0:
                print(f'Indexed {min(i+32,len(job_list))}/{len(job_list)} Train episodes',flush=True)


def main(out):
    index=read(INDEX)
    native={(r['task'],r['episode']):r for r in map(json.loads,(out/'expert_native.jsonl').open())}
    assert len(native)==442 and (out/'expert_native.jsonl').is_file()
    cf_native_path=out/'cf_native_goal_verification.jsonl'
    cf_native={} if not cf_native_path.exists() else {
        (r['task'],r['episode']):r for r in map(json.loads,cf_native_path.open())}
    legal=read(Path(index['legal_split']))['splits']['train']
    records=index['records']
    assert Counter(r['source'] for r in records)=={'expert':442,'cf':3399}
    assert {(r['task'],r['episode']) for r in records if r['source']=='expert'}=={tuple(r) for r in legal['experts']}
    assert {r['episode'] for r in records if r['source']=='cf'}<=set(legal['samples'])
    assert {r['context'] for r in records if r['source']=='cf'}<=set(legal['contexts'])
    old=defaultdict(list)
    for op in map(json.loads,OLD.open()):
        old[op['row']].append(op)
    # Expert first gives immediate evidence for the historical reject and the three priority tasks.
    jobs=[(i,r,old[i],(native if r['source']=='expert' else cf_native).get((r['task'],r['episode'])))
          for i,r in sorted(enumerate(records),key=lambda pair:(pair[1]['source']!='expert',pair[0]))]
    with ThreadPoolExecutor(8) as pool:
        stream_index(out,pool,jobs)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    main(parser.parse_args().out)
