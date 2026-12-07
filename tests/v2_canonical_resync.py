"""Render a Train-only Expert dataset entirely from archived control-boundary states."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import time

import h5py
import numpy as np

from build_wan_robomaster_canonical import pack_geometry, save_h5
from idm_book_sim import local_model, state8
from pilot_wan_robomaster_rebuild import CAMERAS, physics, set_physics, synchronize
from probe_wan_robomaster_replay import render
from wan_robomaster_geometry import Geometry, scene
from wan_v2_event_contract import RESYNC_OBSERVATION, project_expanded
from wan_v2_train_geometry import INDEX, pad_positions


VIEWS=('agentview_rgb','eye_in_hand_rgb')


def digest(path):
    from hashlib import file_digest
    with Path(path).open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def records():
    index=json.loads(INDEX.read_text())
    legal=json.loads(Path(index['legal_split']).read_text())['splits']['train']
    subset=[(i,r) for i,r in enumerate(index['records']) if r['source']=='expert']
    assert len(subset)==442 and {(r['task'],r['episode']) for _,r in subset}=={tuple(r) for r in legal['experts']}
    return subset


def pilots(subset):
    selected={}
    for idx,r in subset:
        task=r['task']
        if task not in selected or (task,r['episode']) in ((0,0),(7,0),(9,4)):
            selected[task]=(idx,r)
    return sorted(selected.values(),key=lambda x:x[1]['task'])


def capture_state(env,state,base_site):
    """Use the archive state verbatim. Apply only the state-derived display-site colours."""
    sim=env.sim
    sim.reset()
    sim.model.site_rgba[:]=base_site
    sim.set_state_from_flattened(state)
    obs=synchronize(env)
    integration=physics(env)
    env._post_process()
    if not np.array_equal(integration,physics(env)):
        set_physics(env,integration)
        obs=env.env._get_observations(force_update=True)
    assert np.array_equal(sim.get_state().flatten(),state)
    return obs, integration


def unwrap(env):
    from OpenGL.GL import GL_RENDERER, glGetString
    value=glGetString(GL_RENDERER)
    return None if value is None else value.decode()


def episode(env,row_id,row,demo,path,preflight):
    start_clock=time.monotonic()
    sim=env.sim
    legacy=Path(row['path'])
    n=row['frames']
    raw_states=demo['states'][1:n+1]
    raw_indices=np.arange(1,n+1,dtype=np.int64)
    assert len(raw_states)==n and np.isfinite(raw_states).all()
    assert np.allclose(np.diff(raw_states[:,0]),.05,rtol=0,atol=1e-7)
    xml=demo.attrs['model_file']
    from hashlib import sha256
    xml_hash=sha256(xml.encode()).hexdigest()
    assert digest(legacy)==row['sha256']
    with h5py.File(legacy,'r') as old:
        a=old['actions'][:]
        assert np.array_equal(a,demo['actions'][1:n]) and a.shape==(n-1,7)
        assert np.isfinite(a).all() and xml_hash==old['raw_xml_sha256'].asstr()[()]
        old_held=old['held'][:]
        old_touch=old['touched'][:]
        old_q=old['proprio'][:]
        old_arm=old['arm_xyz'][:]
        old_objects=old['objects'][:]
        old_mask=old['mask_bits'][:]
        old_names=list(old['names'].asstr()[:])
    env.reset_from_xml_string(local_model(xml))
    sim=env.sim
    sim.reset()
    env.set_init_state(demo['states'][0])
    base_site=sim.model.site_rgba.copy()
    geom=Geometry(env)
    goals=env.env.parsed_problem['goal_state']
    assert old_names==list(geom.names)
    cameras=[sim.model.camera_name2id(v) for v in CAMERAS]
    camera_fov=sim.model.cam_fovy[cameras]
    pads=list(geom.trace.pads)
    images=[[],[]]
    annotation=[]
    props=[]
    points=[]
    site=[]
    core_physics=[]
    p_camera=[]
    r_camera=[]
    contacts=[]
    native=[]
    joints=[]
    robot=env.robots[0]
    for state in raw_states:
        obs,integration=capture_state(env,state,base_site)
        sample=geom.read()
        annotation.append(sample)
        props.append(state8(obs))
        pad=sim.data.geom_xpos[pads].copy()
        assert np.array_equal(pad.mean(0),sample[0])
        points.append(pad)
        site.append(sim.model.site_rgba.copy())
        core_physics.append(integration)
        p_camera.append(sim.data.cam_xpos[cameras].copy())
        r_camera.append(sim.data.cam_xmat[cameras].reshape(2,3,3).copy())
        joints.append(sim.data.qpos[robot._ref_joint_pos_indexes].copy())
        contacts.append([(int(c.geom1),int(c.geom2)) for c in sim.data.contact[:sim.data.ncon]])
        g=[bool(env.env._eval_predicate(goal)) for goal in goals]
        assert all(g)==bool(env.check_success())
        native.append(g)
        for stream,camera in zip(images,CAMERAS,strict=True):
            stream.append(render(env,camera))
    geometry=pack_geometry(annotation,geom)
    angles=np.asarray(props)
    p_camera=np.asarray(p_camera)
    r_camera=np.asarray(r_camera)
    points=np.asarray(points)
    sites=np.asarray(site)
    assert np.allclose(p_camera[:,0],p_camera[0,0],atol=1e-10,rtol=0)
    assert np.allclose(r_camera[:,0],r_camera[0,0],atol=1e-10,rtol=0)
    cam=p_camera[0,0],r_camera[0,0],camera_fov[0]
    kp, kp_valid=project_expanded(points,*cam)
    fk,_=project_expanded(pad_positions(angles),*cam)
    fk_errors=np.linalg.norm(fk-kp,axis=-1)
    assert np.isfinite(fk_errors).all() and fk_errors.max()<1
    assert np.allclose(old_arm,geometry['arm_xyz'],rtol=0,atol=1e-8)
    assert np.allclose(old_objects,geometry['objects'],rtol=0,atol=1e-8)
    obs_data=dict(**geometry,actions=a,proprio=angles,simulation_state=raw_states,
                  sim_integration_state=np.asarray(core_physics),finger_pad_xyz=points,finger_pad_uv=kp,
                  finger_pad_valid=kp_valid,site_rgba=sites,
                  camera_position=p_camera,camera_rotation=r_camera,camera_fovy=camera_fov,
                  contact_offsets=np.r_[0,np.cumsum([len(c) for c in contacts])],
                  contact_geom_pairs=np.asarray([pair for cache in contacts for pair in cache],dtype=np.int32).reshape(-1,2),
                  frame_ok=np.ones(n,dtype=bool),valid_window_starts=np.arange(max(0,n-16),dtype=np.int64),
                  frame_index=np.arange(n,dtype=np.int64),archive_state_index=raw_indices,
                  archive_action_index=raw_indices[:-1],timestamp=raw_states[:,0]-raw_states[0,0],
                  raw_xml_sha256=np.bytes_(xml_hash),goal_predicates=np.asarray(native,dtype=bool),
                  **dict(zip(VIEWS,map(np.asarray,images),strict=True)))
    assert all(obs_data[v].shape==(n,128,128,3) and obs_data[v].dtype==np.uint8 for v in VIEWS)
    # Non-sequential exact regeneration also detects a visual-site state carried from the previous frame.
    switches=np.flatnonzero(np.diff(np.sign(a[:,6])))+1
    changed=np.flatnonzero(np.any(sites[1:]!=sites[:-1],axis=(1,2)))+1
    probes = {0,n//2,n-1}
    if len(switches):
        probes.update(switches[[0,-1]].tolist())
    probes.update(changed[:2].tolist())
    for t in sorted(probes,reverse=True):
        q,integration=capture_state(env,raw_states[t],base_site)
        am,ob,mask,touch,hold=geom.read()
        assert np.array_equal(integration,obs_data['sim_integration_state'][t])
        for recorded,actual in ((angles[t],state8(q)),(am,geometry['arm_xyz'][t]),(ob,geometry['objects'][t]),
                                (mask,geometry['mask_bits'][t]),(touch,geometry['touched'][t]),
                                (hold,geometry['held'][t]),(sites[t],sim.model.site_rgba)):
            assert np.array_equal(recorded,actual)
        assert all(np.array_equal(obs_data[v][t],render(env,c)) for v,c in zip(VIEWS,CAMERAS,strict=True))
    terminal=bool(demo['dones'][-1] and demo['rewards'][-1]>0)
    starts=np.flatnonzero((a[1:,6]<0)&(a[:-1,6]>0))+1
    goal_frames=sorted({n-1,*(t for c in starts for t in range(c+1,min(n-1,c+16)+1))})
    native_record=dict(task=row['task'],episode=row['episode'],end=n-1,goals=goals,archived_terminal_positive=terminal,
                       terminal_verified_success=terminal and all(native[-1]),native_at_end=native[-1],
                       release_probe_states={t:native[t] for t in goal_frames})
    audit=dict(task=row['task'],episode=row['episode'],row=row_id,frames=n,transitions=len(a),
               source_sha256=row['sha256'],state_pose_exact_frames=n,action_array_identical=True,
               external_camera_stable=True,recheck_frames=sorted(probes),
               fk_pad_error_px_max=float(fk_errors.max()),
               held_changes=int(np.count_nonzero(old_held!=geometry['held'])),
               touch_changes=int(np.count_nonzero(old_touch!=geometry['touched'])),
               mask_changed_frames=int(np.any(old_mask!=geometry['mask_bits'],axis=(1,2,3)).sum()),
               site_active_frames=int(np.any(sites!=base_site,axis=(1,2)).sum()),
               max_state_eef_difference_mm=float(1000*np.linalg.norm(angles[:,:3]-old_q[:,:3],axis=1).max()),
               max_raw_joint_difference_rad=float(np.max(np.abs(np.asarray(joints)-demo['obs/joint_states'][:n]))),
               archived_qpos_mapping='observation i = raw states[i+1]; action i = raw actions[i+1]',
               elapsed_s=time.monotonic()-start_clock)
    if preflight:
        audit['renderer']=unwrap(env)
        audit['transition_probe']=transition_probe(env,demo,raw_states,a,angles,base_site)
    info=dict(source='expert',task=row['task'],episode=row['episode'],frames=n,raw=row['raw'],
              state_index='t+1',observation_contract=RESYNC_OBSERVATION,
              historical_path=str(legacy),historical_sha256=row['sha256'],raw_xml_sha256=xml_hash)
    checksum=save_h5(path,obs_data,info)
    return dict(record=info|dict(path=str(path),sha256=checksum,row=row_id,valid_windows=max(n-16,0)),
                audit=audit,native=native_record)


def transition_probe(env,demo,states,actions,proprio,base_site):
    """A diagnostic OSC step from checkpoints; archived experts lack the servo/reducer cache."""
    robot=env.robots[0]
    n=len(actions)
    transition_speed=np.linalg.norm(np.diff(proprio[:,:3],axis=0),axis=1)
    chosen=sorted({int(np.argmax(transition_speed[1:-1]))+1,n//2,n//4})
    probe=[]
    for t in chosen:
        def step_for(command):
            env.sim.reset()
            env.sim.model.site_rgba[:]=base_site
            env.sim.set_state_from_flattened(states[t])
            env.sim.forward()
            env.env.done=False
            env.env.timestep=t
            env.env.cur_time=t/20
            robot.controller.update(force=True)
            robot.controller.reset_goal()
            robot.gripper.current_action=np.zeros(robot.gripper.dof)
            prev=t-1
            gripper_before=actions[prev,6]
            while prev>=0 and actions[prev,6]==gripper_before and t-prev<=5:
                prev-=1
            for _ in range(25*(t-prev-1)):
                robot.gripper.format_action(np.array([gripper_before]))
            env.step(command.copy())
            return state8(synchronize(env))
        assert np.array_equal(actions[t],demo['actions'][t+1])
        q=step_for(actions[t])
        offset=step_for(actions[t-1])
        expected=proprio[t+1]
        probe.append(dict(t=t,archived_next_eef_mm=float(1000*transition_speed[t]),
                          same_index_eef_mm=float(1000*np.linalg.norm(q[:3]-expected[:3])),
                          minus_one_action_eef_mm=float(1000*np.linalg.norm(offset[:3]-expected[:3])),
                          same_index_finger_mm=float(1000*np.abs(q[6:]-expected[6:]).max())))
    return probe


def run_batch(job):
    out, raw, rows, preflight=job
    env=scene(Path(raw))
    try:
        with h5py.File(raw,'r') as f:
            for idx,r in rows:
                path=out/'expert'/f'{r["task"]}_{r["episode"]}.h5'
                summary=path.with_suffix('.json')
                if summary.is_file():
                    existing=json.loads(summary.read_text())
                    assert digest(path)==existing['record']['sha256']
                    continue
                if path.exists():
                    path.rename(path.with_suffix(f'.orphan-{time.time_ns()}.h5'))
                result=episode(env,idx,r,f[f"data/demo_{r['episode']}"],path,preflight)
                tmp=summary.with_suffix('.tmp')
                tmp.write_text(json.dumps(result,allow_nan=False)+'\n')
                tmp.replace(summary)
                print(f'{path.stem} {r["frames"]} frames {result["audit"]["elapsed_s"]:.1f}s',flush=True)
    finally:
        env.close()


def main(out,mode,rank,world,workers):
    subset=records()
    preflight=mode=='pilot'
    if preflight:
        subset=pilots(subset)
        out=out/'pilot'
    else:
        assert (out/'pilot_complete.json').is_file()
    (out/'expert').mkdir(parents=True,exist_ok=True)
    by_task=defaultdict(list)
    for idx,r in subset[rank::world]:
        by_task[r['raw']].append((idx,r))
    jobs=[(out,path,rows[i:i+4],preflight) for path,rows in by_task.items() for i in range(0,len(rows),4)]
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        list(pool.map(run_batch,jobs))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('mode',choices=['pilot','full'])
    parser.add_argument('rank',type=int)
    parser.add_argument('world',type=int)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    main(args.out,args.mode,args.rank,args.world,args.workers)
