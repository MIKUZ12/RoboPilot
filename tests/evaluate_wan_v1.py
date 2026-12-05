"""Cold-start, no-training paired interventions. No inferred actions are edited by the scheduler."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import time

import h5py
import numpy as np
import torch

from open_wam.evals.video_artifacts import decode_latent_video_chunks,to_uint8
from open_wam.integrations.libero_rollout import LIBERO_ROLLOUT_VIEW_KEYS,extract_libero_rollout_observation
from audit_wan_v1_data import V0,digest
from eval_wan_robomaster_v0_closed import ClosedStart,Geometry,make_env,packed,project,put,writer,chart,track,state8,cosine
from idm_book_data import write_json
from idm_book_sim import ASSETS
from v05_oracle_trajectory_scheduler import PhysicalEvidence,Scheduler,stable,placed,stages
from wan_v1_network import WAM,Condition


def torch_value(model,x):
    return torch.as_tensor(np.asarray(x),device=model.empty_text.device,dtype=torch.float32)


def intent(model,geom,target,uv,close):
    raw=geom.read()[2]
    masks=np.unpackbits(raw[[0,geom.names.index(target)+1]],axis=-1,count=128)
    g=np.tile([float(not close),float(close)],(1,16,1))
    return Condition(torch_value(model,masks[None,0:1]),torch_value(model,masks[None,1:2]),
                     torch_value(model,uv[None]),torch_value(model,g))


def infer(model,obs,c,chunk):
    dev=model.empty_text.device
    rgb=extract_libero_rollout_observation(obs)
    v={name:torch.from_numpy(rgb[key][None,None].copy()) for name,key in zip(model.config.data.camera_names,LIBERO_ROLLOUT_VIEW_KEYS,strict=True)}
    q=torch_value(model,state8(obs)[None])
    seed=173+chunk*2
    def noise(shape,offset,dtype):
        return torch.randn(shape,device=dev,dtype=dtype,generator=torch.Generator(device=dev).manual_seed(seed+offset))
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
        anchor=model.encode(v)
        assert anchor.shape==(1,48,1,8,16)
        start=time.perf_counter()
        z,actions,kv=model.sample(anchor,noise((1,48,4,8,16),0,anchor.dtype),noise((1,16,7),1,torch.float32),c,q)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        video=torch.cat((anchor,z),dim=2)
        views=[to_uint8(decode_latent_video_chunks(model.pipe,[view.contiguous()],decode_device=dev))
               for view in video.chunk(2,dim=-1)]
    pred=np.concatenate(views,axis=2)
    assert pred.shape==(17,128,256,3) and actions.shape==(1,16,7) and torch.isfinite(actions).all()
    return pred,actions[0].float().cpu().numpy(),kv,elapsed


def write_video(path,frames):
    import cv2
    import imageio_ffmpeg
    frames=np.asarray(frames)
    if frames.ndim!=4 or not len(frames) or frames.shape[-1]!=3 or frames.dtype!=np.uint8:
        raise ValueError(f"Expected nonempty RGB uint8 frames, got {frames.shape} {frames.dtype}")
    height,width=frames.shape[1:3]
    with tempfile.NamedTemporaryFile(dir=Path(path).parent,suffix='.mp4',delete=False) as tmp:
        tmp_path=Path(tmp.name)
    try:
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo',
             '-pix_fmt','rgb24','-s',f'{width}x{height}','-r','20','-i','pipe:0',
             '-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','18',
             '-movflags','+faststart',str(tmp_path)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
            try:
                for frame in frames:
                    encoder.stdin.write(np.ascontiguousarray(frame).data)
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"Video encoding failed for {path}")
        cap=cv2.VideoCapture(str(tmp_path))
        try:
            for i in range(len(frames)):
                ok,image=cap.read()
                if not ok or image.shape[:2]!=(height,width):
                    raise RuntimeError(f"Failed to decode frame {i} of {path}")
            if cap.grab():
                raise RuntimeError(f"Unexpected additional frames in {path}")
        finally:
            cap.release()
        tmp_path.chmod(0o644)
        os.replace(tmp_path,path)
    finally:
        tmp_path.unlink(missing_ok=True)


def contrast(model,env,start,target,folder,*,prefix=None):
    folder.mkdir(parents=True,exist_ok=False)
    rows=[]
    baseline_kv=None
    cases=(("left",-.04,False),("right",.04,False),("open",0.,False),("close",0.,True))
    for label,side,close in cases:
        obs=start.restore(env)
        if prefix is not None:
            for action in prefix:
                obs,*_=env.step(action)
        geom=Geometry(env)
        evidence=PhysicalEvidence(env)
        pad=geom.read()[0].copy()
        # Paired feasible horizontal moves at initial height, plus stationary OPEN/CLOSE.
        traj=pad+np.linspace(1/16,1,16)[:,None]*np.array([0.,side,0.])
        uv=project(traj,geom.calibration)
        c=intent(model,geom,target,uv,close)
        frames,act,kv,seconds=infer(model,obs,c,0)
        baseline=(label=="left" or label=="open")
        if baseline:
            baseline_kv=kv
        layer_delta=[float(torch.stack([(x-y).float().norm() for x,y in zip(p,q,strict=True)]).norm())
                     for p,q in zip(kv,baseline_kv,strict=True)]
        sim_frames=[packed(extract_libero_rollout_observation(obs))]
        xyz=[pad]
        width=[float(np.abs(obs["robot0_gripper_qpos"]).sum())]
        for a in act:
            obs,done=evidence.execute(np.clip(a,-1,1))
            xyz.append(evidence.measure()[0])
            width.append(float(np.abs(obs["robot0_gripper_qpos"]).sum()))
            sim_frames.append(packed(extract_libero_rollout_observation(obs)))
            if evidence.rows[-1]["success"]:
                break
        n=len(xyz)-1
        actual=project(np.array(xyz),geom.calibration)
        gen_move=track(frames[:n+1,:,:128],actual[0])
        real_move=track(np.asarray(sim_frames)[:,:,:128],actual[0])
        write_video(folder/f"{label}_generated.mp4",frames)
        write_video(folder/f"{label}_real.mp4",sim_frames)
        rows.append(dict(condition=label,anchor_sha256=hashlib.sha256(sim_frames[0].tobytes()+qbytes(start)).hexdigest(),
                    first_kv_difference_l2_by_layer=layer_delta,actual_pad_xyz=np.asarray(xyz).tolist(),
                    actual_delta_m=(np.asarray(xyz[-1])-pad).tolist(),actions=act.tolist(),finger_width_m=width,
                    command_close_fraction=float((act[:n,-1]>0).mean()),desired_uv=uv.tolist(),
                    generated_delta_px=gen_move,executed_delta_px=(actual[-1]-actual[0]).tolist(),
                    executed_tracker_delta_px=real_move,seconds=seconds))
    assert len({r["anchor_sha256"] for r in rows})==1
    write_json("condition_swaps.json",rows,folder)


def qbytes(start):
    return start.q.tobytes()


def train_probe(model,out,step):
    rows=json.loads((V0/"train_index.json").read_text())["records"]
    row=next(r for r in rows if r["source"]=="expert" and r["task"]==4 and r["episode"]==0)
    assert row["windows"][0][0]==0
    case=dict(task=4,demo=0,hdf5=row["raw"],bddl=str(ASSETS/"bddl_files/libero_10"/
                (Path(row["raw"]).name.removesuffix("_demo.hdf5")+".bddl")))
    env=make_env(case)
    try:
        start=ClosedStart(env,case)
        contrast(model,env,start,"alphabet_soup_1",out/"train_probes"/f"step_{step:04}")
    finally:
        env.close()


def sealed_cases():
    folder=V0/"Val-v0-frozen"
    assert digest(folder/"manifest.json")==json.loads((folder/"seal.json").read_text())["sha256"]
    rows=json.loads((folder/"manifest.json").read_text())["cases"]
    assert len(rows)==12 and len({(c["task"],c["demo"],c["kind"]) for c in rows})==12
    return rows


def read_plans(case):
    plan=[]
    for route in case["routes"]:
        p=Path(route["path"]).resolve(strict=True)
        assert p.parent==V0/"Val-v0-frozen" and digest(p)==route["sha256"]
        with np.load(p,allow_pickle=False) as f:
            plan.append({k:f[k] for k in f.files})
    return plan


def rollout(model,env,start,case,plans,i,folder):
    folder.mkdir(parents=True,exist_ok=False)
    obs=start.restore(env)
    geom=Geometry(env)
    physical=PhysicalEvidence(env,book=case["task"]==9)
    scheduler=Scheduler(case,plans[i],plans[1-i] if case["kind"]=="path" else None)
    scheduler.attach(physical)
    initial=packed(extract_libero_rollout_observation(obs))
    xyz=[geom.read()[0]]
    desired=[project(xyz[0],geom.calibration)]
    events={}
    details=[]
    dev=SimpleNamespace(device=model.empty_text.device)
    generated,real=[writer(folder/f"{key}.mp4") for key in ("generated","executed")]
    t=0
    start_time=time.perf_counter()
    try:
        put(generated,initial)
        put(real,initial)
        while t<case["horizon"]:
            # The existing oracle returns the remaining pad path and the current masks.
            # Object trajectory and old phase are never passed to the V1 model.
            cond,uv=scheduler.condition(dev,geom,plans[i],t,geom.calibration)
            stage=scheduler.stage
            close=stage in ("grasp","carry")
            grip=torch_value(model,np.tile([float(not close),float(close)],(1,16,1)))
            inputs=Condition(cond.masks[:,0:1],cond.masks[:,1:2],cond.arm_uv,grip)
            video,actions,cache,seconds=infer(model,obs,inputs,t//16)
            del cache
            first=t
            local_real=[packed(extract_libero_rollout_observation(obs))]
            target=scheduler.segments[scheduler.object_index].name
            for k,a in enumerate(actions[:min(16,case["horizon"]-t)]):
                obs,_=physical.execute(np.clip(a,-1,1))
                t+=1
                state=physical.rows[-1]
                for name,v in state["targets"].items():
                    if v["move"]>=.025 and name not in events:
                        events[name]=t
                desired.append(uv[k])
                xyz.append(np.asarray(state["pad_world"]))
                local_real.append(packed(extract_libero_rollout_observation(obs)))
                put(real,local_real[-1])
                put(generated,video[k+1])
                if state["success"]:
                    break
            actual=project(np.asarray(xyz[first:t+1]),geom.calibration)
            gen=track(video[:len(actual),:,:128],actual[0])
            trace=np.asarray(xyz[first+1:t+1])
            estimated=[track(video[:j+1,:,:128],actual[0]) for j in range(1,len(actual))]
            held=[r["targets"][target]["bilateral"] and r["targets"][target]["lift"] for r in physical.rows[first:t]]
            reference=np.array(scheduler.blocks[-1]["arm_world"])[:len(trace)]
            details.append(dict(t=first,end=t,target=target,stage=stage,grip="close" if close else "open",
                       normalized_actions=actions.tolist(),actual_arm_xyz_m=trace.tolist(),planned_arm_xyz_m=reference.tolist(),
                       actual_uv=actual.tolist(),planned_uv=uv.tolist(),held_valid=held,seconds=seconds,
                       generated_tracker_px=estimated,generated_displacement_px=gen,actual_displacement_px=(actual[-1]-actual[0]).tolist(),
                       track_error_px=[float(np.linalg.norm(actual[0]+d-uv[j])) if d is not None else None for j,d in enumerate(estimated)],
                       video_action_error_px=[float(np.linalg.norm(actual[0]+d-actual[j+1])) if d is not None else None for j,d in enumerate(estimated)],
                       held_path_cm=(100*np.linalg.norm(trace-reference,axis=-1)[held]).tolist()))
            if physical.rows[-1]["success"]:
                break
        summary=physical.summarize()
        expected=case["expected_order"][i] if case["kind"]=="order" else None
        first_contact=next((list(k for k,v in r["targets"].items() if v["touch"]) for r in physical.rows if any(v["touch"] for v in r["targets"].values())),[])
        stable_targets=[n for n in geom.names if any(stable(physical.rows[max(0,j-6):j],n) for j in range(1,t+1))]
        released=[n for n in geom.names if any(placed(physical.rows[max(0,j-3):j],n,physical) for j in range(1,t+1))]
        report=dict(task=case["task"],demo=case["demo"],kind=case["kind"],route=i,initial_hash=hashlib.sha256(initial.tobytes()+qbytes(start)).hexdigest(),
                    success=summary["success"],forensics=summary,onsets=events,order=list(events),expected_order=expected,first_contact=first_contact,
                    stable=stable_targets,released=released,retries=scheduler.output()["retries"],steps=t,horizon=case["horizon"],
                    wall_s=time.perf_counter()-start_time,model_s=sum(b["seconds"] for b in details))
        write_json("metrics.json",report,folder)
        write_json("blocks.json",details,folder)
        write_json("scheduler.json",scheduler.output(),folder)
        write_json("physical.json",physical.rows,folder)
        chart(folder/"target_and_execution.jpg",initial[:,:128],np.asarray(desired),project(np.asarray(xyz),geom.calibration))
        return report
    finally:
        generated.release()
        real.release()


def local_operations(model,env,start,case,plans,folder):
    """Use registered expert actions only to prepare local held/grasp states, before model control."""
    folder.mkdir(parents=True,exist_ok=False)
    plan=plans[0]
    seg=stages(plan,case,plans[1])[0]
    with h5py.File(case["hdf5"]) as f:
        acts=f[f"data/demo_{case['demo']}/actions"]
        prefix=acts[1:seg.release+1].copy()
    contrast(model,env,start,seg.name,folder/"same_start")
    rows=[]
    for op,begin in (("grasp",max(0,seg.grasp-8)),("transport",seg.carry),("place",seg.release),("retry",seg.grasp)):
        for perturb in (False,True):
            obs=start.restore(env)
            geom=Geometry(env)
            ph=PhysicalEvidence(env,book=case["task"]==9)
            for a in prefix[:begin]:
                obs,_=ph.execute(a)
            held_before=stable(ph.rows[-6:],seg.name)
            if op in ("transport","place") and not held_before:
                rows.append(dict(op=op,perturb=perturb,anchor=begin,admissible=False,reason="expert prefix did not establish verified grip"))
                continue
            local=[]
            retries=recovered=False
            for j in range(3):
                pad=geom.read()[0]
                idx=min(begin+16*j,seg.end)
                if op=="grasp" or op=="retry":
                    near=np.linalg.norm(pad-plan["pad"][seg.grasp])<=.045
                    close=bool(near)
                    if op=="retry" and j==0:
                        close=False
                        retries=True
                    limit=seg.carry if close else seg.grasp
                elif op=="place":
                    _,obj,_,_,_=geom.read()
                    from v05_oracle_trajectory_scheduler import near_release
                    close=not near_release(plan,seg,pad,obj[geom.names.index(seg.name)])
                    limit=seg.release if close else seg.end
                else:
                    close=True
                    limit=seg.release
                ids=np.minimum(np.arange(idx+1,idx+17),limit)
                uv=project(plan["pad"][ids],geom.calibration)
                if perturb:
                    uv[:,1]+=1.5*np.sin(np.linspace(0,np.pi,16))
                c=intent(model,geom,seg.name,uv,close)
                generated,cmd,kv,seconds=infer(model,obs,c,j)
                del kv
                actual=[packed(extract_libero_rollout_observation(obs))]
                coords=[pad]
                for a in cmd:
                    obs,_=ph.execute(np.clip(a,-1,1))
                    coords.append(ph.rows[-1]["pad_world"])
                    actual.append(packed(extract_libero_rollout_observation(obs)))
                    if ph.rows[-1]["success"]:
                        break
                end_held=stable(ph.rows[-6:],seg.name)
                recovered|=retries and j>0 and end_held
                n=len(coords)-1
                start_uv=project(pad,geom.calibration)
                gen=track(generated[:n+1,:,:128],start_uv)
                cur=project(np.asarray(coords[-1]),geom.calibration)
                tag=f"{op}_{int(perturb)}_{j}"
                write_video(folder/f"{tag}_generated.mp4",generated)
                write_video(folder/f"{tag}_executed.mp4",actual)
                local.append(dict(chunk=j,grip_close=close,actions=cmd.tolist(),pad_xyz=np.asarray(coords).tolist(),
                        width_m=ph.rows[-1]["finger_width_m"],stable=end_held,goal_released=placed(ph.rows,seg.name,ph),
                        target_uv=uv.tolist(),generated_delta_px=gen,actual_delta_px=(cur-start_uv).tolist(),
                        generated_actual_endpoint_error_px=float(np.linalg.norm(start_uv+gen-cur)) if gen is not None else None,
                        model_s=seconds))
                if ph.rows[-1]["success"]:
                    break
            rows.append(dict(op=op,perturb=perturb,anchor=begin,admissible=True,held_before=held_before,
                             retry_issued=retries,recovered=bool(recovered),chunks=local))
    write_json("local_operations.json",rows,folder)


def evaluate(out,rank,step=2000):
    workers=int(os.environ.get("WAN_V1_EVAL_WORLD","4"))
    assert workers in (4,8) and 0<=rank<workers
    from train_wan_v1 import write
    folder=out/f"val{step}"/f"rank{rank}"
    folder.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(173)
    dev=torch.device("cuda:0")
    m=WAM(dev,folder)
    sd=torch.load(out/f"step_{step:04}.pt",map_location="cpu",weights_only=True)
    assert sd["step"]==step
    trainable={k:p for k,p in m.named_parameters() if p.requires_grad}
    assert sd["model"].keys()==trainable.keys()
    with torch.no_grad():
        for k,p in trainable.items():
            p.copy_(sd["model"][k])
    del sd
    for idx,case in enumerate(sealed_cases()):
        if idx%workers!=rank:
            continue
        plans=read_plans(case)
        env=make_env(case)
        try:
            start=ClosedStart(env,case)
            root=out/f"val{step}"/case["kind"]/f"{case['task']}_{case['demo']}"
            for i in range(2):
                rollout(m,env,start,case,plans,i,root/str(i))
            if case["kind"]=="path" and (case["task"],case["demo"]) in ((4,7),(7,14),(9,14)):
                local_operations(m,env,start,case,plans,root/"local")
        finally:
            env.close()
    write(folder/"complete.json",dict(rank=rank))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("rank",type=int,choices=range(8))
    p.add_argument("--step",type=int,choices=(2000,4000,8000),default=2000)
    args=p.parse_args()
    evaluate(args.out,args.rank,args.step)
