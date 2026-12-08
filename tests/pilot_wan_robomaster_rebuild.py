"""Build and verify the three-task Train-only CF recovery pilot."""

import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from idm_book_data import ROOT, VIEWS, write_json
from idm_book_sim import state8
from probe_wan_robomaster_replay import camera, overlay, project, read_member, render
from vta_cf_ablation_data import verify_split
from vta_tracks_data import Tracks
from wan_robomaster_geometry import Geometry, scene, store


VERSION='libero10-train-cf-synchronized-pilot-v1'
STATE_KIND=mujoco.mjtState.mjSTATE_INTEGRATION
CAMERAS=('agentview','robot0_eye_in_hand')
STARTS={1:2572,6:43034,9:2589}
PHASES=['FREE','PRE','INTERACT','POST']
CTRL=('goal_pos','goal_ori','initial_joint','new_update','relative_ori','ori_ref',
      'ee_pos','ee_ori_mat','joint_pos','joint_vel','ee_pos_vel','ee_ori_vel',
      'mass_matrix','J_full','J_pos','J_ori','torques')


def physics(env):
    model=env.sim.model._model
    value=np.empty(mujoco.mj_stateSize(model,STATE_KIND),dtype=np.float64)
    mujoco.mj_getState(model,env.sim.data._data,value,STATE_KIND)
    return value


def set_physics(env,value):
    mujoco.mj_setState(env.sim.model._model,env.sim.data._data,value,STATE_KIND)
    env.sim.forward()
    # Recompute positions and contacts for the saved qpos without replacing
    # integration inputs, including the solver warm start, on the next step.
    mujoco.mj_setState(env.sim.model._model,env.sim.data._data,value,STATE_KIND)


def synchronize(env):
    set_physics(env,physics(env))
    return env.env._get_observations(force_update=True)


def initialize_cf(env, boundary):
    env.seed(173)
    env.reset()
    env.sim.set_state_from_flattened(boundary.copy())
    return synchronize(env)


def control_state(env):
    robot=env.robots[0]
    assert robot.controller.interpolator_pos is None and robot.controller.interpolator_ori is None
    return dict(gripper=robot.gripper.current_action.copy(),timestep=env.env.timestep,
                cur_time=env.env.cur_time,done=env.env.done,
                ctrl={k:deepcopy(getattr(robot.controller,k)) for k in CTRL if hasattr(robot.controller,k)})


def set_control_state(env,data):
    robot=env.robots[0]
    robot.gripper.current_action=data['gripper'].copy()
    for key,value in data['ctrl'].items():
        setattr(robot.controller,key,deepcopy(value))
    for key in ('timestep','cur_time','done'):
        setattr(env.env,key,data[key])


def digest(path):
    with path.open('rb') as f:
        import hashlib
        return hashlib.file_digest(f,'sha256').hexdigest()


def metadata(db):
    contexts={r['context_id']:r for r in map(json.loads,(db.cf/'contexts.jsonl').open())}
    rows={e:db.samples[e] for e in db.splits['train']['samples']}
    groups=[]
    accepted_train = ROOT/'data_provenance/b1-mixed-xhjWiqIK/manifest.json'
    if not accepted_train.is_file():
        accepted_train = ROOT/'experiments/b1-mixed-xhjWiqIK/manifest.json'
    prior=json.loads(accepted_train.read_text())['train']
    for task,ep in STARTS.items():
        start=rows[ep]
        ctx=start['context_id']
        assert ctx in db.splits['train']['contexts'] and start['task_id']==task
        other=sorted(e for e,r in rows.items() if r['context_id']==ctx and e!=ep)
        if task==6:
            assert 47799 in other
            other.remove(47799)
            other.insert(0,47799)
        groups.append((task,[start,*(rows[e] for e in other[:2])],contexts[ctx]))
        if not other:
            pair=next(p for p in prior if p['task']==task and p['context']!=ctx)
            seed_rows=[rows[e] for e in pair['ids']]
            assert pair['context'] in db.splits['train']['contexts']
            assert all(r['context_id']==pair['context'] for r in seed_rows)
            groups.append((task,seed_rows,contexts[pair['context']]))
    return groups


def stages(touched,held,object_xyz):
    diffs=np.linalg.norm(np.diff(object_xyz,axis=0),axis=-1)
    moving=np.concatenate((np.zeros_like(diffs[:1]),diffs),axis=0)>.0015
    result=np.zeros(touched.shape,dtype=np.uint8)
    for k in range(touched.shape[1]):
        contact=touched[:,k]
        interact=held[:,k] | (contact & moving[:,k])
        if not interact.any():
            continue
        runs=np.flatnonzero(interact)
        for start,end in zip(runs[:-1],runs[1:]):
            if 1<end-start<=3:
                interact[start:end+1]=True
        result[:,k]=3
        result[:runs[0],k]=1
        result[interact,k]=2
    return result


def target_window(phases,t,targets,explicit=None):
    region=phases[t:t+17]
    if explicit in targets:
        obj=targets.index(explicit)
    else:
        counts=(region==2).sum(axis=0)
        if counts.any():
            if (counts==counts.max()).sum()!=1:
                return -1
            obj=int(counts.argmax())
        else:
            distance=[]
            for track in phases.T:
                active=np.flatnonzero(track==2)
                distance.append(np.abs(active-(t+8)).min() if len(active) else np.inf)
            if not np.isfinite(min(distance)) or distance.count(min(distance))!=1:
                return -1
            obj=int(np.argmin(distance))
    return obj if phases[:,obj].any() else -1


def compare_source(env,boundary,actions,old,views,history):
    calib=camera(env)
    q=history['proprio']
    eef=np.linalg.norm(q[:,:3]-old[:,:3],axis=1)*1000
    projected=project(q[:,:3],calib)-project(old[:,:3],calib)
    pixels=np.linalg.norm(projected,axis=1)
    angle=(Rotation.from_rotvec(q[:,3:6])*Rotation.from_rotvec(old[:,3:6]).inv()).magnitude()
    finger=np.abs(q[:,6:]-old[:,6:]).max(axis=1)*1000
    errors=[np.abs(a.astype(np.int16)-v.astype(np.int16)).mean(axis=(1,2,3))
            for a,v in zip(views,history['rgb'],strict=True)]
    flipped=float(np.abs(views[0][0,::-1].astype(np.int16)-history['rgb'][0][0].astype(np.int16)).mean())
    if len(actions)>16:
        obs=initialize_cf(env,boundary)
        shifted=[state8(obs)]
        for action in actions[1:17]:
            env.step(action)
            obs=synchronize(env)
            shifted.append(state8(obs))
        shift=np.linalg.norm(np.asarray(shifted)[:,:3]-old[:17,:3],axis=1)*1000
    else:
        shift=None
    rows=[dict(t=t,eef_mm=float(eef[t]),rotation_deg=float(np.rad2deg(angle[t])), fingers_mm=float(finger[t]),
               external_duv=projected[t].tolist(),external_px=float(pixels[t]),
               rgb_mae_255=[float(mae[t]) for mae in errors],
               recovered_object_xyz_m=history['objects'][t].tolist(),
               touched=history['touched'][t].tolist(),held=history['held'][t].tolist()) for t in range(len(q))]
    find=lambda a,limit:next((int(i) for i in np.flatnonzero(a>=limit)),None)
    return dict(frames=rows,source_object_3d_available=False,
        source_camera_calibration_available=False,projection_note='Same verified local camera applied to both EEF series.',
        first_exceedance=dict(eef_1mm=find(eef,1),eef_5mm=find(eef,5),eef_10mm=find(eef,10),projection_1px=find(pixels,1)),
        max_eef_mm=float(eef.max()),max_projection_px=float(pixels.max()),
        same_index_first_16_mean_eef_mm=float(eef[1:17].mean()),
        shifted_actions_first_16_mean_eef_mm=None if shift is None else float(shift[1:].mean()),
        frame_zero_flip_mae_255=flipped)


def one(env,db,row,context,folder):
    ep=row['sample_id']
    boundary,=read_member(db.cf,context,('simulator_state',))
    actions,old,*old_rgb=read_member(db.cf,row,('future_actions','observation.state',
                                             *('observation.images.'+v for v in VIEWS)))
    assert len(actions)==128 and len(old)==129
    obs=initialize_cf(env,boundary)
    geom=Geometry(env)
    file=folder/f'cf_{ep}.npz'
    xml=folder/f'cf_{ep}.xml'
    xml.write_text(env.env.model.get_xml())
    arrays=[]
    rgb=[[],[]]
    controllers=[]
    camera_series=[]
    camera_fovy=[]
    s=env.sim
    camids=[s.model.camera_name2id(k) for k in CAMERAS]
    contacts=[]
    for t in range(129):
        phy=physics(env)
        p,o,m,touch,held=geom.read()
        arrays.append((phy,state8(obs),p,o,m,touch,held))
        ctl=control_state(env)
        controllers.append(ctl)
        camera_series.append((s.data.cam_xpos[camids].copy(),s.data.cam_xmat[camids].reshape(-1,3,3).copy()))
        camera_fovy.append(s.model.cam_fovy[camids].copy())
        contacts.append([(int(c.geom1),int(c.geom2)) for c in s.data.contact[:s.data.ncon]])
        for key,stream in zip(CAMERAS,rgb,strict=True):
            stream.append(render(env,key))
        if t<128:
            env.step(actions[t])
            obs=synchronize(env)
    phys,q,arm,objects,masks,touched,held=map(np.asarray,zip(*arrays,strict=True))
    p,rot=map(np.asarray,zip(*camera_series,strict=True))
    video=dict(zip(VIEWS,map(np.asarray,rgb),strict=True))
    calib=geom.calibration
    arm_uv=project(arm,calib)
    obj_uv=project(objects,calib)
    phases=stages(touched,held,objects)
    index=[0,16,48,96,128]
    rerender=[]
    for i in index:
        set_physics(env,phys[i])
        ar,ob,mask,*_=geom.read()
        assert np.max(np.abs(ar-arm[i]))<1e-8 and np.max(np.abs(ob-objects[i]))<1e-8,(ep,i,ar-arm[i],ob-objects[i])
        assert np.array_equal(mask,masks[i])
        same=[np.array_equal(render(env,cam),video[key][i]) for cam,key in zip(CAMERAS,VIEWS,strict=True)]
        assert all(same),(ep,i,same)
        rerender.append(i)
    store(file,sim_integration_state=phys,proprio=q,actions=actions,arm_xyz=arm,objects=objects,
          arm_uv=arm_uv,obj_uv=obj_uv,mask_bits=masks,touched=touched,held=held,phase=phases,
          names=np.asarray(geom.names),camera_position=p,camera_rotation=rot,camera_fovy=np.asarray(camera_fovy),
          camera_intrinsics_px=np.array([calib[2],calib[2],63.5,63.5]),
          timestep=np.asarray([a['timestep'] for a in controllers]),cur_time=np.asarray([a['cur_time'] for a in controllers]),
          terminal=np.asarray([a['done'] for a in controllers]),
          grip_servo_target=np.asarray([np.pad(a['gripper'],(0,2-len(a['gripper']))) for a in controllers]),
          grip_servo_size=np.asarray([len(a['gripper']) for a in controllers]),
          contact_offsets=np.r_[0,np.cumsum([len(z) for z in contacts])],
          contact_geom_pairs=np.asarray([pair for frame in contacts for pair in frame]).reshape(-1,2),
          **{f'osc_{key}':np.stack([a['ctrl'][key] for a in controllers])
             for key in controllers[0]['ctrl'] if all(a['ctrl'][key] is not None for a in controllers)},
          **video)
    whole=dict(proprio=q,rgb=list(video.values()),objects=objects,touched=touched,held=held)
    report=compare_source(env,boundary,actions,old,old_rgb,whole)
    if ep==2572:
        write_json('cf2572_recovery_per_frame.json',report,folder)
    interactions=[i for i in range(113) if (phases[i:i+17]==2).any()]
    anchors=sorted(set([0,48,96]+([interactions[len(interactions)//2]] if interactions else [])))
    panels=[]
    for t in anchors:
        scope=slice(t,t+17)
        selected=target_window(phases,t,list(geom.names),row.get('object_name'))
        selected_masks=np.unpackbits(masks[t,[0,max(0,selected)+1]],axis=-1,count=128).astype(bool)
        if selected<0:
            selected_masks[1]=False
            object_curve=None
            labels=np.zeros(17,dtype=np.uint8)
        else:
            object_curve=obj_uv[scope,selected]
            labels=phases[scope,selected]
        img=Image.new('RGB',(1536,553))
        d=ImageDraw.Draw(img)
        d.text((6,6),'Same-state external RGB',fill='white')
        d.text((518,6),'Same-state wrist RGB',fill='white')
        label='FREE' if selected<0 else geom.names[selected]
        d.text((1030,6),f'External Mask and 16-step projection / {label}',fill='white')
        for i,k in enumerate(VIEWS):
            img.paste(Image.fromarray(video[k][t]).resize((512,512),Image.Resampling.NEAREST),(i*512,23))
        img.paste(overlay(video[VIEWS[0]][t],selected_masks,arm_uv[scope],object_curve),(1024,23))
        d.text((6,537),'Episode phase from t through t+16: '+' '.join(PHASES[i] for i in labels),fill='white')
        panel=folder/f'task{row["task_id"]}_cf{ep}_t{t:03d}.jpg'
        img.save(panel,quality=90)
        panels.append(dict(t=t,selected_target=None if selected<0 else geom.names[selected],
                           mask_pixels=selected_masks.sum(axis=(1,2)).tolist(),path=str(panel),
                           phase=[PHASES[i] for i in labels],max_source_eef_mm=max(x['eef_mm'] for x in report['frames'][t:t+17])))
    return dict(branch=row,context=context,xml=str(xml),xml_sha256=digest(xml),npz=str(file),sha256=digest(file),
                data_kind='synchronized replay only',rerendered_exact_frames=rerender,
                phase_counts={name:{p:int((phases[:,i]==k).sum()) for k,p in enumerate(PHASES)}
                              for i,name in enumerate(geom.names)},panels=panels,
                sample_source_max_eef_mm=report['max_eef_mm'])


def judge_pairs(rows):
    output=[]
    for a,b in combinations(rows,2):
        ctx=a['context']['context_id']
        assert ctx==b['context']['context_id']
        with np.load(a['npz']) as x,np.load(b['npz']) as y:
            keys=(*VIEWS,'sim_integration_state','mask_bits','proprio','camera_position','camera_rotation',
                  'grip_servo_target','grip_servo_size',*(k for k in x.files if k.startswith('osc_')))
            mismatches=[k for k in keys if not np.array_equal(x[k][0],y[k][0])]
            same=not mismatches and a['xml_sha256']==b['xml_sha256']
            geom=float(np.linalg.norm(x['arm_xyz'][16]-y['arm_xyz'][16]))
            uv=float(np.linalg.norm(x['arm_uv'][16]-y['arm_uv'][16]))
            action_diff=float(np.linalg.norm(x['actions'][:16,:3].sum(0)-y['actions'][:16,:3].sum(0)))
            output.append(dict(context=ctx,task=a['branch']['task_id'],branches=[a['branch']['sample_id'],b['branch']['sample_id']],
                               start=0,shared_full_state_and_images=same,initial_mismatches=mismatches,branch_divergence_m=geom,
                               branch_divergence_px=uv,action_sum_xyz_diff=action_diff,
                               eligible_b1=bool(same and geom>=.035 and uv>=6 and action_diff>=.25)))
    return output


def build(root):
    folder=root/VERSION
    folder.mkdir(exist_ok=False)
    db=Tracks()
    verify_split(db)
    records=[]
    pairs=[]
    try:
        for task,rows,ctx in metadata(db):
            env=scene(db.paths[task])
            try:
                subset=[one(env,db,r,ctx,folder) for r in rows]
            finally:
                env.close()
            records.extend(subset)
            pairs.extend(judge_pairs(subset))
            print('synchronized task',task,'branches',[r['branch']['sample_id'] for r in subset],flush=True)
        output=dict(version=VERSION,split='Train',no_payloads_outside_train=True,resolution=[128,128],
                    flip='single renderer-to-upright vertical flip; no resize',frame_convention='obs[t] then action[t]',
                    state_type='mjSTATE_INTEGRATION',state_flags=int(STATE_KIND),mujoco_version=mujoco.__version__,
                    branches=records,pairs=pairs)
        write_json('manifest.json',output,folder)
        print('B1 pilot',[(p['branches'],p['eligible_b1']) for p in pairs],flush=True)
    finally:
        db.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    build(p.parse_args().root.resolve())
