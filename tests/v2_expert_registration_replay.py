"""Run same-state appearance and geometry counterfactuals on legal Train frames."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import time

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from idm_book_sim import local_model, state8
from pilot_wan_robomaster_rebuild import CAMERAS, synchronize
from probe_wan_robomaster_replay import project, render
from v2_expert_registration_stats import LIMITS, inputs
from canonical_report_drawing import label
from wan_robomaster_geometry import Geometry, scene


VIEWS=('agentview_rgb','eye_in_hand_rgb')


def metrics(images, ref):
    dif=np.abs(np.asarray(images,dtype=np.int16)-ref.astype(np.int16))
    return np.r_[dif.mean((1,2,3)), (dif.max(-1)>12).mean((1,2))]


def renders(env):
    return np.stack([render(env,k) for k in CAMERAS])


def view_project(env,cam,xyz):
    model,data=env.sim.model,env.sim.data
    i=model.camera_name2id(cam)
    return project(xyz,(data.cam_xpos[i],data.cam_xmat[i].reshape(3,3)*[1,-1,-1],
                        64/np.tan(np.deg2rad(model.cam_fovy[i])/2)))


def aligned_arm(env, joints, fingers):
    robot=env.robots[0]
    env.sim.data.qpos[robot._ref_joint_pos_indexes]=joints
    env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes]=fingers
    env.sim.forward()


def wrist_only(env,current_pos,current_rot):
    import mujoco
    model,data=env.sim.model,env.sim.data
    wrist=model.camera_name2id(CAMERAS[1])
    body=model.cam_bodyid[wrist]
    base_rot=data.body_xmat[body].reshape(3,3)
    q=np.zeros(4)
    mujoco.mju_mat2Quat(q,np.ascontiguousarray((base_rot.T @ current_rot).flatten()))
    model.cam_pos[wrist]=(current_pos-data.body_xpos[body])@base_rot
    model.cam_quat[wrist]=q
    env.sim.forward()


def restore(env,state,rgba,*,observe=False):
    env.sim.model.site_rgba[:]=rgba
    env.sim.set_state_from_flattened(state)
    if observe:
        return synchronize(env)
    env.sim.forward()


def previous_substep(env):
    import mujoco
    model, data = env.sim.model, env.sim.data
    if model.opt.integrator != int(mujoco.mjtIntegrator.mjINT_EULER):
        return False
    qpos = data.qpos.copy()
    mujoco.mj_integratePos(model._model, qpos, data.qvel, -model.opt.timestep)
    data.qpos[:] = qpos
    env.sim.forward()
    return True


def reconcile_sites(env,state,rgba):
    env._post_process()
    corrected=env.sim.model.site_rgba.copy()
    changed=np.flatnonzero((rgba!=corrected).any(axis=1))
    # Restore the same recorded physical state. The only surviving change is the site display colour.
    if len(changed):
        restore(env,state,corrected)
    return corrected,changed


def projected_wrist(env):
    d=env.sim.data
    wrist=env.sim.model.camera_name2id(CAMERAS[1])
    return d.cam_xpos[wrist].copy(),d.cam_xmat[wrist].reshape(3,3).copy()


def heat(one,two):
    a=np.abs(one.astype(np.int16)-two.astype(np.int16)).max(axis=-1)
    shade=cv2.applyColorMap(np.minimum(a*4,255).astype(np.uint8),cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(shade,cv2.COLOR_BGR2RGB)


def overlay(rgb, overlay_mask, keypoints):
    x=rgb.copy()
    if overlay_mask is not None:
        x[overlay_mask] = (.45*x[overlay_mask]+.55*np.array([10,225,175])).astype(np.uint8)
    x=cv2.resize(x,(256,256),interpolation=cv2.INTER_NEAREST)
    for j,p in enumerate(keypoints):
        if np.isfinite(p).all() and (p>=0).all() and (p<=127).all():
            cv2.drawMarker(x,tuple(np.round(p*2).astype(int)),((86,216,255),(255,181,88),(250,250,250))[j],
                           cv2.MARKER_CROSS,11,2)
    return x


def plot(folder,key,record,raw,old,new,substep,subpixels,arm,mask,points):
    sheet=Image.new('RGB',(1864,670),'#162134')
    d=ImageDraw.Draw(sheet)
    obj=record.get('target') or '无绑定目标'
    label(d,(16,12),f'Expert Train T{record["task"]}/D{record["episode"]} t={record["frame"]}  {obj}',28,'white')
    label(d,(16,53),'同一真实观测。分割仅叠在外图，青橙为两指垫，白为三维中点的像素投影。',19,'#dae7f6')
    for j, title in enumerate(('原始 HDF5 RGB','Canonical 复现','最大通道像素差','原图 + Canonical 几何',
                               '仅同步可视 site','同帧回推 2 ms 后','回推 2 ms 后像素差')):
        x=16+j*264
        label(d,(x,90),title,19,'white')
        for v in (0,1):
            y=118+v*273
            imgs=(raw[v],old[v],heat(raw[v],old[v]),overlay(raw[v],mask if v==0 else None,points[v]),new[v],
                  substep[v],heat(raw[v],substep[v]))
            im=Image.fromarray(imgs[j]).resize((256,256),Image.Resampling.NEAREST)
            sheet.paste(im,(x,y))
    dst=folder/f'{key}.jpg'
    sheet.save(dst,quality=92)
    np.savez_compressed(folder/f'{key}.npz', raw_rgb=raw,canonical_render=old,site_matched=new,
                        previous_substep=substep,previous_substep_points=subpixels,
                        raw_joints_with_sites=arm,mask=mask,points=points)


def plan(groups,catalog):
    by_task=defaultdict(list)
    for idx,windows in groups.items():
        by_task[catalog[idx]['task']].append((idx,windows))
    selected={}
    for task,ep in sorted(by_task.items()):
        # Choose from independently affected episodes, not from the new intervention results.
        best=[]
        for idx,w in ep:
            r=catalog[idx]
            with h5py.File(r['path'],'r') as f:
                err=f['registration_errors'][:]
            t=sorted({tt for ww in w for tt in json.loads(ww['violating_frames'])})
            score=np.maximum(err[t,4],err[t,6]/.02)
            b=int(np.argmax(score))
            best.append((float(score[b]),idx,t[b],int(t[0])))
        best.sort(reverse=True)
        picks=[best[0],best[len(best)//2],best[-1]]
        if task==0:
            r0=next((entry for entry in best if catalog[entry[1]]['episode']==0),None)
            if r0:
                picks.append(r0)
        for _,idx,peak,first in picks:
            selected[idx]=sorted({peak,first})
    return selected


def witness(env,states,rgb,t,rgba,ref,corrected,poses,grip,raw_obs,geom,old,new):
    model,d=env.sim.model,env.sim.data
    wrist=model.camera_name2id(CAMERAS[1])
    local_pos=model.cam_pos[wrist].copy()
    local_quat=model.cam_quat[wrist].copy()
    baseline_cam=projected_wrist(env)
    baseline_objs=np.array([geom.trace._pose(name)[0] for name in geom.names])
    diagnostics={}
    d_q=d.qpos[env.robots[0]._ref_joint_pos_indexes].copy()
    diagnostics['max_joint_delta_rad']=float(np.abs(d_q-poses[t]).max())
    aligned_arm(env,poses[t],grip[t])
    q=state8(env.env._get_observations(force_update=True))
    diagnostics['raw_joint_fk_eef_error_mm']=float(1000*np.linalg.norm(q[:3]-raw_obs[:3]))
    measured=projected_wrist(env)
    diagnostics['wrist_position_delta_mm']=float(1000*np.linalg.norm(measured[0]-baseline_cam[0]))
    diagnostics['wrist_rotation_delta_deg']=float(np.degrees(Rotation.from_matrix(measured[1]@baseline_cam[1].T).magnitude()))
    diag=renders(env)
    diagnostics['raw_joints_site_metrics']=metrics(diag,ref).tolist()
    assert np.allclose(np.array([geom.trace._pose(name)[0] for name in geom.names]),baseline_objs,atol=1e-10)
    restore(env,states[t+1],corrected)
    try:
        wrist_only(env,*measured)
        diagnostics['wrist_camera_only_metrics']=metrics(renders(env),ref).tolist()
    finally:
        model.cam_pos[wrist]=local_pos
        model.cam_quat[wrist]=local_quat
        restore(env,states[t+1],corrected)
    temporal={}
    for offset in (-2,-1,0,1,2):
        if not 0<=t+1+offset<len(states):
            continue
        restore(env,states[t+1+offset],rgba)
        reconcile_sites(env,states[t+1+offset],rgba)
        temporal[str(offset)]=metrics(renders(env),ref).tolist()
    candidates=[x for x in temporal if x!='0']
    diagnostics['offset_metrics']=temporal
    diagnostics['best_wrist_state_offset']=int(min(temporal,key=lambda k:temporal[k][1]))
    diagnostics['best_other_state_ratio']=min(temporal[k][1] for k in candidates)/max(temporal['0'][1],1e-8)
    restore(env,states[t+1],corrected)
    return diagnostics,diag


def worker(job):
    out,raw,items=job
    results=[]
    env=scene(Path(raw))
    begin=time.monotonic()
    try:
        with h5py.File(raw,'r') as f:
            for idx,row,windows,selected in items:
                ep=row['episode']
                demo=f[f'data/demo_{ep}']
                states=demo['states'][:]
                joint=demo['obs/joint_states'][:]
                grip=demo['obs/gripper_states'][:]
                targets=defaultdict(Counter)
                multiplicity=Counter()
                for w in windows:
                    for t in json.loads(w['violating_frames']):
                        targets[t][w['object']]+=1
                        multiplicity[t]+=1
                times=sorted(targets)
                with h5py.File(row['path'],'r') as c:
                    n=row['frames']
                    xml=demo.attrs['model_file']
                    assert sha256(xml.encode()).hexdigest()==c['raw_xml_sha256'].asstr()[()]
                    assert np.array_equal(c['actions'][:],demo['actions'][1:n])
                    assert all(demo['obs'][k].shape[1:]==(128,128,3) and demo['obs'][k].dtype==np.uint8 for k in VIEWS)
                    env.reset_from_xml_string(local_model(xml))
                    env.sim.reset()
                    env.set_init_state(states[0])
                    rgba=env.sim.model.site_rgba.copy()
                    geom=Geometry(env)
                    names=c['names'].asstr()[:].tolist()
                    assert list(geom.names)==names
                    errors=c['registration_errors'][:]
                    proprio=c['proprio'][:]
                    arm=c['arm_xyz'][:]
                    xyz=c['objects'][:]
                    ref_rgb=np.stack([demo['obs'][k][times][:,::-1] for k in VIEWS],axis=1)
                    for t,ref in zip(times,ref_rgb,strict=True):
                        obs=restore(env,states[t+1],rgba,observe=True)
                        q=state8(obs)
                        a=renders(env)
                        am=metrics(a,ref)
                        rgba_mod,delta=reconcile_sites(env,states[t+1],rgba)
                        b=renders(env) if len(delta) else a
                        bm=metrics(b,ref)
                        consistent=bool(np.max(np.abs(am-errors[t,3:]))<1e-7)
                        flags=[env.sim.model.site_id2name(int(j)) for j in delta]
                        orig_ok=bool((errors[t,:3]<=LIMITS[:3]).all())
                        witness_case=t in selected
                        candidate=bool(consistent and orig_ok and len(delta) and (bm<=LIMITS[3:]).all())
                        physical=None
                        canonical_mask=True
                        if witness_case or candidate:
                            eef,physical_xyz,masks,touch,hold=geom.read()
                            restored_error=np.r_[1000*np.linalg.norm(q[:3]-proprio[t,:3]),
                                                np.linalg.norm(project(q[:3],geom.calibration)-project(proprio[t,:3],geom.calibration)),
                                                1000*np.abs(q[6:]-proprio[t,6:]).max()]
                            physical=bool(np.max(np.abs(restored_error-errors[t,:3]))<1e-7
                                          and np.allclose(eef,arm[t],rtol=0,atol=1e-8)
                                          and np.allclose(physical_xyz,xyz[t],rtol=0,atol=1e-8)
                                          and np.array_equal(touch,c['touched'][t])
                                          and np.array_equal(hold,c['held'][t]))
                            canonical_mask=bool(np.array_equal(masks,c['mask_bits'][t]))
                        certified=bool(candidate and physical and canonical_mask)
                        natural=targets[t].most_common(1)[0][0]
                        rv=dict(row=idx,task=row['task'],episode=ep,frame=t,baseline=am.tolist(),site_corrected=bm.tolist(),
                                archived_reproduced=consistent,visual_sites=flags,
                                site_alpha=[(float(rgba[j,3]),float(rgba_mod[j,3])) for j in delta],
                                site_changed_pixels=[int(x) for x in np.any(a!=b,axis=-1).sum((1,2))],
                                rotation_error_deg=float(np.degrees((Rotation.from_rotvec(q[3:6])*
                                                   Rotation.from_rotvec(proprio[t,3:6]).inv()).magnitude())),
                                eef_error_mm=float(errors[t,0]),pose_and_contact_match=physical,
                                canonical_mask_match=canonical_mask if candidate or witness_case else None,
                                site_certified=certified,site_certified_byte_exact=bool(certified and np.array_equal(b,ref)),
                                target=natural,multiplicity=multiplicity[t])
                        if witness_case:
                            p=env.sim.data.geom_xpos[list(geom.trace.pads)].copy()
                            p=np.concatenate((p,p.mean(axis=0,keepdims=True)),axis=0)
                            points=np.stack([view_project(env,cam,p) for cam in CAMERAS])
                            j=names.index(natural)+1 if natural in names else 0
                            mask=np.unpackbits(c['mask_bits'][t,j],axis=-1,count=128).astype(bool)
                            diag,robot_img=witness(env,states,ref_rgb,t,rgba,ref,rgba_mod,joint,grip,proprio[t],geom,a,b)
                            rv.update(diag)
                        saved_rot=Rotation.from_rotvec(proprio[t,3:6])
                        if previous_substep(env):
                            pre=renders(env)
                            prev=state8(env.env._get_observations(force_update=True))
                            subm=metrics(pre,ref)
                            eef_prev,objs_prev,masks_prev,touch_prev,hold_prev=geom.read()
                            p_prev=env.sim.data.geom_xpos[list(geom.trace.pads)].copy()
                            z_prev=1000*np.linalg.norm(prev[:3]-proprio[t,:3])
                            raw_rotation=np.degrees((Rotation.from_rotvec(prev[3:6])*saved_rot.inv()).magnitude())
                            rv.update(previous_substep=subm.tolist(),
                                      substep_ms=float(1000*env.sim.model.opt.timestep),
                                      substep_raw_eef_error_mm=float(z_prev),substep_raw_rotation_deg=float(raw_rotation),
                                      substep_arm_center_change_mm=float(1000*np.linalg.norm(eef_prev-arm[t])),
                                      substep_objects_change_mm=float(1000*np.linalg.norm(objs_prev-xyz[t],axis=-1).max()),
                                      substep_mask_pixel_changes=int(np.unpackbits(np.bitwise_xor(masks_prev,c['mask_bits'][t]),axis=-1).sum()),
                                      substep_touch_changed=not np.array_equal(touch_prev,c['touched'][t]),
                                      substep_held_changed=not np.array_equal(hold_prev,c['held'][t]),
                                      substep_byte_exact=bool(np.array_equal(pre,ref)))
                            if witness_case:
                                p_prev=np.concatenate((p_prev,p_prev.mean(axis=0,keepdims=True)),axis=0)
                                subpixels=np.stack([view_project(env,cam,p_prev) for cam in CAMERAS])
                        else:
                            rv['previous_substep']=None
                            pre=b
                            if witness_case:
                                subpixels=points
                        if witness_case:
                            key=f'T{row["task"]}_D{ep:02d}_t{t:03d}'
                            plot(out/'figures',key,rv,ref,a,b,pre,subpixels,robot_img,mask,points)
                            rv['figure']=str(out/'figures'/f'{key}.jpg')
                        results.append(rv)
    finally:
        env.close()
    print(f'Task {items[0][1]["task"]} batch {len(items)} episodes, {len(results)} frames, {time.monotonic()-begin:.1f}s',flush=True)
    return results


def main(out,workers):
    catalog,groups=inputs()
    selected=plan(groups,catalog)
    grouped=defaultdict(list)
    for idx,w in groups.items():
        r=catalog[idx]
        grouped[r['raw']].append((idx,r,w,selected.get(idx,())))
    jobs=[(out,raw,rows[a:a+11]) for raw,rows in grouped.items() for a in range(0,len(rows),11)]
    (out/'figures').mkdir(exist_ok=True)
    with (out/'frame_replay.jsonl').open('w',buffering=1) as target, \
            ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
        for result in pool.map(worker,jobs):
            for r in result:
                target.write(json.dumps(r,allow_nan=False)+'\n')
    assert sum(1 for _ in (out/'frame_replay.jsonl').open())==9751


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    main(args.out,args.workers)
