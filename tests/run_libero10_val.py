"""Frozen stage2 LIBERO-10 Val evaluation, with resumable paired rollouts."""

import argparse
from collections import defaultdict
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import torch

from b1_stage2 import Stage2
from diagnose_b1_place import initialize, read
from eval_b1_mixed import guidance
from idm_book_data import Demo, VIEWS, write_json
from idm_book_sim import state8
from libero10_val_cases import BOOK_600, STAGE2, make_env
from libero10_val_trace import ValContact
from open_wam.integrations.libero_rollout import extract_libero_rollout_observation
from open_wam.runtime.planning_contracts import PlannerRequest
import run_vta_val_baseline as native
from vta_tracks_data import Tracks


CHECKPOINTS = (400,600)


def cases(root):
    return read(root/"panel_manifest.json")["cases"]


def route_path(root,step,case,route):
    return root/route/f"{step:04d}"/f"task{case['task']}"/f"demo{case['demo']}"


def panel(rt,demo,artifact,folder,route):
    start,latent,action = artifact
    with torch.inference_mode():
        state = rt.pipeline.visual_tower.frontend.snapshot_runtime_state()
        try:
            generated = native.decoded(rt,{k:v.to(rt.runtime_device) for k,v in latent.items()})
        finally:
            rt.pipeline.visual_tower.frontend.restore_runtime_state(state)
    idx = np.minimum(start+np.arange(17),demo.length-1)
    expert = np.concatenate([np.ascontiguousarray(demo.images[v][idx,::-1]) for v in VIEWS],axis=2)
    canvas = Image.new("RGB",(256*5,148*2))
    draw = ImageDraw.Draw(canvas)
    for row,(name,video) in enumerate((("Expert fixed clock",expert),(route,generated))):
        for col,t in enumerate((0,4,8,12,16)):
            x,y=256*col,148*row
            draw.text((x+3,y+3),f"{name} t={start+t}  external | wrist",fill="white")
            canvas.paste(Image.fromarray(video[t]),(x,y+20))
    path=folder/f"representative_t{start:03d}.jpg"
    canvas.save(path,quality=92)
    write_json("panel.json",dict(chunk_start=start,commands=action),folder)
    return str(path)


@torch.inference_mode()
def run_case(job,root,case,step,route):
    folder=route_path(root,step,case,route)
    if (folder/"metrics.json").exists():
        return
    assert [case["task"],case["demo"]] in job.db.splits["val"]["experts"]
    folder.mkdir(parents=True,exist_ok=True)
    demo=Demo(case["demo"],raw=case["hdf5"])
    env=make_env(case)
    try:
        obs=initialize(env,demo)
        reset_error=float(np.max(np.abs(state8(obs)-demo.proprio[0])))
        assert reset_error<2e-3,(case,reset_error)
        trace=ValContact(env,book=case["task"]==9)
        uv=job.db.uv(case["task"],demo.proprio[:,:3])
        current=extract_libero_rollout_observation(obs)
        planner,request=native.first_request(job.rt,job.comp,case["demo"],"empty",current,task_id=case["task"])
        artifacts,times=[],[]
        start_time=time.monotonic()
        for j in range(0,case["deadline"],16):
            # None is the original no-residual path. Zero pixel coordinates
            # would still generate nonzero Fourier features and MLP tokens.
            path = None if route=="zero" else uv[np.minimum(j+np.arange(17),demo.length-1)]
            rec = {}
            with native.instrument(job.rt,job.comp,rec),guidance(job.rt,job.mod,path,1.):
                prediction = planner.plan(request)
            observations=[current]
            executed=[]
            for action_step in prediction.steps[:min(16,case["deadline"]-j)]:
                action=np.clip(action_step.raw_action,-1,1)
                obs,terminal=trace.execute(action)
                current=extract_libero_rollout_observation(obs)
                observations.append(current)
                executed.append(action)
                planner.artifacts.executed(action,current,timestep=j+len(executed),
                                           terminal=terminal,success=trace.rows[-1]["success"])
                if terminal:
                    break
            artifacts.append((j,{k:rec[k].cpu() for k in ("pred","i0")},[a.tolist() for a in executed]))
            times.append([rec["VTA"],rec["A"]])
            if terminal:
                break
            request=PlannerRequest(prediction.session,tuple(observations),tuple(executed),j,j+len(executed),
                                   True,"val",len(artifacts))
        metrics=trace.summarize()
        t=metrics["representative_t"]
        artifact=artifacts[(t-1)//16]
        montage=panel(job.rt,demo,artifact,folder,
                      f"Stage2-{step} {'zero' if route=='zero' else 'expert track'}")
        result=dict(**metrics,task=case["task"],demo=case["demo"],checkpoint=step,route=route,
                    expert_steps=case["expert_controls"],deadline=case["deadline"],max_initial_error=reset_error,
                    seed=173,trajectory_cfg=1.,text_cfg=1.,panel=montage,
                    inference_s=np.median(times,axis=0).tolist(),seconds=time.monotonic()-start_time)
        write_json("trace.json",trace.rows,folder)
        write_json("metrics.json",result,folder)
        print("VAL_RESULT",step,case["task"],case["demo"],route,result["success"],result["steps"],flush=True)
    finally:
        env.close()


def import_book(root):
    selected=[c for c in cases(root) if c["task"]==9]
    for case in selected:
        for step in CHECKPOINTS:
            dest=route_path(root,step,case,"tracked")
            if (dest/"metrics.json").exists():
                continue
            parent=STAGE2 if step==400 else BOOK_600
            source=parent/f"closed/{step:04d}/cfg1/demo{case['demo']}"
            historical=read(source/"metrics.json")
            recorded=read(source/"trajectory.json")["controls"]
            demo=Demo(case["demo"],raw=case["hdf5"],load_images=False)
            env=make_env(case,cameras=False)
            try:
                initialize(env,demo)
                trace=ValContact(env,book=True)
                for row in recorded:
                    obs,_=trace.execute(np.asarray(row["action"]))
                    assert np.max(np.abs(state8(obs)[:3]-row["eef"]))<1e-5
                result=trace.summarize()
                assert result["success"]==historical["place"] and result["steps"]==historical["steps"]
                assert result["collision"]==historical["collision"]
                assert abs(result["peak_force_n"]-historical["peak_force_n"])<1e-4
            finally:
                env.close()
            # Choose the closest existing block to the representative failure.
            panels=list(source.glob("*t[0-9][0-9][0-9].jpg"))
            visual=min(panels,key=lambda p:abs(int(p.stem[-3:])-(result["representative_t"]-1)//16*16))
            result["_recomputed_generic_lift"]=result["lifted"]
            result["lifted"]=historical["grasp"]
            result.update(task=9,demo=case["demo"],checkpoint=step,route="tracked",
                          expert_steps=case["expert_controls"],deadline=case["deadline"],seed=173,
                          trajectory_cfg=1.,text_cfg=1.,panel=str(visual),source=str(source),
                          seconds=historical["seconds"],inference_s=historical["median_vta_a_seconds"])
            dest.mkdir(parents=True,exist_ok=True)
            write_json("trace.json",trace.rows,dest)
            write_json("metrics.json",result,dest)


def select_zero(root):
    successes=defaultdict(list)
    for case in cases(root):
        result=read(route_path(root,600,case,"tracked")/"metrics.json")
        if result["success"]:
            successes[case["task"]].append(case)
    choices=sorted(successes)
    rng=np.random.default_rng([173,600])
    if len(choices)>5:
        choices=sorted(rng.choice(choices,size=5,replace=False).tolist())
    selected=[successes[k][int(rng.integers(len(successes[k])))] for k in choices]
    write_json("zero_manifest.json",dict(successful_tasks=sorted(successes),cases=selected,
               sampling="One uniformly sampled successful demo per selected task, seed [173,600].",
               condition="No trajectory token residual, same empty text and all other settings."),root)
    return selected


def evaluate(root,mode,shard,world,tasks):
    selected=cases(root)
    suffix="_tasks"+"-".join(map(str,tasks)) if tasks else ""
    worker=root/f"worker_{mode}_{shard}{suffix}"
    worker.mkdir(exist_ok=True)
    manifest=worker/"manifest.json"
    if not manifest.exists():
        manifest.symlink_to(STAGE2/"manifest.json")
    job=Stage2(worker,0,f"cuda:{torch.cuda.device_count()-1}")
    try:
        if mode=="counterfactual":
            job.restore(STAGE2/"checkpoint_0600.pt",600)
            job.out=root/"cf600/multi/B1"
            job.out.mkdir(parents=True,exist_ok=True)
            job.audit(job.cf(job.manifest["val"][0],"val")[0])
            for seed in (271,409):
                job.monitor(600,seed)
            return
        if mode=="full":
            jobs=[(step,case,"tracked") for case in selected
                  if case["task"]!=9 and (not tasks or case["task"] in tasks) for step in CHECKPOINTS]
        else:
            jobs=[(600,case,"zero") for case in read(root/"zero_manifest.json")["cases"]]
        current=None
        with patch.object(native,"SEED",173):
            for step,case,route in jobs[shard::world]:
                if (route_path(root,step,case,route)/"metrics.json").exists():
                    continue
                if current!=step:
                    job.restore(STAGE2/f"checkpoint_{step:04d}.pt",step)
                    job.mod.eval().requires_grad_(False)
                    job.lora.eval().requires_grad_(False)
                    assert not any(p.requires_grad for p in job.rt.pipeline.parameters())
                    assert not any(p.requires_grad for p in job.comp.runtime.pipeline.parameters())
                    current=step
                run_case(job,root,case,step,route)
    finally:
        job.db.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=("replay-book","counterfactual","full","select-zero","zero"))
    parser.add_argument("--worker",type=int,default=0)
    parser.add_argument("--world",type=int,default=1)
    parser.add_argument("--tasks",nargs="+",type=int,choices=range(9))
    args=parser.parse_args()
    assert 0<=args.worker<args.world
    if args.mode=="replay-book":
        import_book(args.root)
    elif args.mode=="select-zero":
        select_zero(args.root)
    else:
        evaluate(args.root,args.mode,args.worker,args.world,args.tasks)
