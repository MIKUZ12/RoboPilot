"""Verify full-length CF replay fidelity before attaching rendered masks."""

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import tarfile

from libero.libero.envs.env_wrapper import ControlEnv
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from robosuite.utils.camera_utils import get_camera_segmentation

from idm_book_data import ROOT, VIEWS, write_json
from idm_book_sim import ASSETS, state8
from vta_cf_ablation_data import verify_split
from vta_tracks_data import Tracks


TASKS=(1,6,9)
ANCHORS=(0,48,96)


def read_member(dataset, record, keys):
    with tarfile.open(dataset/record["shard"],"r:") as tar:
        with np.load(io.BytesIO(tar.extractfile(record["path"]).read()),allow_pickle=False) as obj:
            return [obj[k] for k in keys]


def render(env, name):
    return np.ascontiguousarray(env.sim.render(camera_name=name,height=128,width=128)[::-1])


def camera(env):
    i=env.sim.model.camera_name2id("agentview")
    data=env.sim.data
    rot=data.cam_xmat[i].reshape(3,3).copy()*[1,-1,-1]
    return data.cam_xpos[i].copy(),rot,64/np.tan(np.deg2rad(env.sim.model.cam_fovy[i])/2)


def project(xyz, calibration):
    p,axes,f=calibration
    c=(xyz-p)@axes
    assert (c[...,2]>0).all()
    return 63.5+f*c[...,:2]/c[...,2:]


def overlay(rgb, masks, arm, obj):
    result=np.asarray(rgb,dtype=np.float32).copy()
    for mask,color in zip(masks,([0,220,110],[244,60,30]),strict=True):
        result[mask]=.55*result[mask]+.45*np.array(color)
    image=Image.fromarray(result.astype(np.uint8)).resize((512,512),Image.Resampling.NEAREST)
    canvas=ImageDraw.Draw(image)
    for curve,color in ((arm,"yellow"),(obj,"magenta")):
        if curve is None:
            continue
        pts=[tuple(v) for v in ((curve+.5)*4-.5)]
        canvas.line(pts,fill=color,width=3)
        x,y=pts[0]
        canvas.ellipse((x-4,y-4,x+4,y+4),fill=color)
    return image


def geometry(env):
    model=env.sim.model
    body_names=[model.body_id2name(int(b)) or "" for b in model.geom_bodyid]
    arm_ids=[i for i,b in enumerate(body_names) if b.startswith(("robot0_link","gripper0"))]
    target=next(g[1] for g in env.env.parsed_problem["goal_state"] if g[0] in ("on","in"))
    contact=model.geom_name2id
    collision=[contact(g) for g in env.env.get_object(target).contact_geoms]
    obj_ids=[i for i,b in enumerate(body_names) if b==target or b.startswith(target+"_")]
    assert obj_ids
    geom_id=max(collision,key=lambda g:float(model.geom_size[g].prod()))
    fingers=env.robots[0].gripper.important_geoms
    pads=[[contact(g) for g in fingers[side+"_fingerpad"]] for side in ("left","right")]
    return target,arm_ids,obj_ids,geom_id,pads,collision


def segmentation(env,arm_ids,obj_ids):
    seg=get_camera_segmentation(env.sim,"agentview",128,128)
    typ,idx=seg[...,0],seg[...,1]
    geom=typ==int(mujoco.mjtObj.mjOBJ_GEOM)
    return np.asarray([geom & np.isin(idx,ids) for ids in (arm_ids,obj_ids)])


def run(root,restore):
    data=Tracks()
    verify_split(data)
    contexts={r["context_id"]:r for r in map(json.loads,(data.cf/"contexts.jsonl").read_text().splitlines())}
    candidates=defaultdict(list)
    for key in sorted(data.splits["train"]["samples"]):
        row=data.samples[key]
        candidates[row["task_id"]].append(row)
    results=[]
    try:
        for task in TASKS:
            ref=candidates[task][0]
            ctx=contexts[ref["context_id"]]
            assert ctx["context_id"] in data.splits["train"]["contexts"]
            boundary,=read_member(data.cf,ctx,("simulator_state",))
            actions,truth,*video=read_member(data.cf,ref,("future_actions","observation.state",
                                            *("observation.images."+v for v in VIEWS)))
            assert actions.shape==(128,7) and truth.shape==(129,8)
            bddl=ASSETS/"bddl_files/libero_10"/(data.paths[task].name.removesuffix("_demo.hdf5")+".bddl")
            env=ControlEnv(bddl_file_name=str(bddl),use_camera_obs=False,has_offscreen_renderer=True,
                           camera_heights=128,camera_widths=128,control_freq=20,ignore_done=True)
            try:
                env.seed(173)
                env.reset()
                if restore=="wrapper":
                    obs=env.set_init_state(boundary.copy())
                else:
                    env.sim.set_state_from_flattened(boundary.copy())
                    env.sim.forward()
                    obs=env.env._get_observations(force_update=True)
                if restore in ("servo-measured","servo-open","servo-closed"):
                    grip=env.robots[0].gripper
                    position=np.mean(np.abs(truth[0,-2:]))
                    desired={'servo-measured':np.clip(1-2*position/.04,-1.,1.),
                             'servo-open':-1.,'servo-closed':1.}[restore]
                    grip.current_action=np.array([-1.,1.])*desired
                    env.robots[0].controller.reset_goal()
                calib=camera(env)
                sim=env.sim
                target,arm_ids,obj_ids,geom_id,pads_by_side,_=geometry(env)
                pad_ids=sum(pads_by_side,[])
                states,pads,objects=[],[],[]
                snapshots={}
                for t in range(129):
                    states.append(state8(obs))
                    pads.append(sim.data.geom_xpos[pad_ids].mean(axis=0))
                    objects.append(sim.data.geom_xpos[geom_id].copy())
                    if t in ANCHORS:
                        gen=[render(env,k) for k in ("agentview","robot0_eye_in_hand")]
                        masks=segmentation(env,arm_ids,obj_ids)
                        snapshots[t]=(gen,masks)
                    if t<128:
                        obs,*_=env.step(actions[t])
                observed=np.asarray(states)
                arm_uv=project(np.asarray(pads),calib)
                obj_uv=project(np.asarray(objects),calib)
                pixel_error=np.linalg.norm(project(truth[:,:3],calib)-project(observed[:,:3],calib),axis=1)
                windows=[]
                for t,(views,masks) in snapshots.items():
                    outputs=[]
                    for i,v in enumerate(video):
                        rgb=v[t]
                        err=float(np.abs(rgb.astype(np.int16)-views[i]).mean())
                        flip=float(np.abs(rgb[::-1].astype(np.int16)-views[i]).mean())
                        outputs.append(dict(mae_u8=err,flipped_mae_u8=flip))
                    name=f"task{task}_cf{ref['sample_id']}_t{t:03d}.jpg"
                    # Overlay on the actual replay RGB. The adjacent archived
                    # RGB makes disagreements with the source visible.
                    frame=overlay(views[0],masks,arm_uv[t:t+17],obj_uv[t:t+17])
                    canvas=Image.new("RGB",(1024,538))
                    canvas.paste(Image.fromarray(video[0][t]).resize((512,512),Image.Resampling.NEAREST),(0,26))
                    canvas.paste(frame,(512,26))
                    draw=ImageDraw.Draw(canvas)
                    draw.text((8,6),"Archived CF RGB",fill="white")
                    draw.text((520,6),"Same replay RGB, masks and future tracks",fill="white")
                    canvas.save(root/name,quality=91)
                    windows.append(dict(t=t,replay_vs_source_rgb=outputs,
                                        replay_mask_pixels=[int(m.sum()) for m in masks],
                                        wrist_external_ee_max_mm=float(1000*np.linalg.norm(
                                            (observed-truth)[t:t+17,:3],axis=1).max()),
                                        eef_max_projection_px=float(pixel_error[t:t+17].max()),panel=name))
                result=dict(task=task,sample=ref["sample_id"],context=ctx["context_id"],target=target,restore=restore,
                            reset_eef_mm=float(1000*np.linalg.norm((observed-truth)[0,:3])),
                            full_eef_median_mm=float(1000*np.median(np.linalg.norm(
                                (observed-truth)[:,:3],axis=1))),
                            full_eef_max_mm=float(1000*np.max(np.linalg.norm((observed-truth)[:,:3],axis=1))),
                            headless_direct_action_index="observation[t] + future_actions[t]",
                            windows=windows)
                results.append(result)
                print(result,flush=True)
            finally:
                env.close()
    finally:
        data.close()
    write_json("cf_replay_audit.json",results,root)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--restore",choices=("wrapper","builder","servo-measured","servo-open","servo-closed"),
                        default="wrapper")
    args=parser.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    run(args.root,args.restore)
