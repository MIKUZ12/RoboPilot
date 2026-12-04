"""Read out the fixed validation panel and replay two held-out multi-object tasks."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "experiments/idm-asymmetric-r1"
OUT = BASE / "zero_diagnosis/cross"
TARGETS = {5: ("alphabet_soup_1","tomato_sauce_1"), 7: ("porcelain_mug_1","white_yellow_mug_1")}


def read(path):
    return json.loads(path.read_text())


def write(name, data, directory=OUT):
    directory.mkdir(parents=True,exist_ok=True)
    (directory/name).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def val_ledger():
    import sys
    sys.path.insert(0,str(ROOT/"code/OpenWAM/scripts"))
    from finetune_asymmetric_libero_idm import LiberoWindows
    data=LiberoWindows(ROOT/"dataset",BASE/"split.json")
    out={}
    for version,step in (("v2",1100),("v3",450)):
        rows=[r for r in read(BASE/f"ft_{version}/val_{step:04}.json")["windows"] if r["phase"]=="open"]
        for r in rows:
            closing=data.action_sequence(r["source"],r["task"],r["episode"])[:,6]>0
            r["position_in_record"]=("after_prior_close" if closing[:r["start"]].any()
                                     else "before_first_close" if closing.any() else "record_always_open")
        def counts(group):
            return dict(windows=len(group),false=sum(r["false_close_steps"] for r in group),
                        steps=sum(r["open_steps"] for r in group),first_false=sum(r["first_pred_close"] for r in group))
        out[version]=dict(tasks={i:counts([r for r in rows if r["task"]==i]) for i in range(10)},
                          position={k:counts([r for r in rows if (r["start"]==0)==v]) for k,v in (("t0",True),("later",False))},
                          first_closure={k:counts([r for r in rows if r["position_in_record"]==k])
                                         for k in ("before_first_close","after_prior_close","record_always_open")},
                          sources={k:counts([r for r in rows if r["source"]==k]) for k in ("real_demo","counterfactual_dynamics")},
                          total=counts(rows),windows=rows)
    data.close()
    write("val_distribution.json",out)
    return out


def rollout(task,run=None):
    import idm_book_data
    from idm_book_data import Demo, first_close
    from idm_book_sim import ASSETS, cameras, start_demo, state8
    from eval_asymmetric_idm import TrainedBookPolicy
    from libero.libero.envs import OffScreenRenderEnv
    import torch
    torch.set_num_threads(4)
    # Both tasks tie for the lowest pure-open error in both snapshots.
    ledger=read(OUT/"val_distribution.json")
    assert all(ledger[v]["tasks"][str(task)]["false"]==0 for v in ledger)
    candidates=read(BASE/"split.json")["splits"]["val"]["experts"]
    taken={r["episode"] for r in read(BASE/"ft60/val_panel.json") if r["source"]=="real_demo" and r["task"]==task}
    number=min(n for t,n in candidates if t==task and n not in taken)
    prompt=next(r["prompt"] for r in read(ROOT/"dataset/LIBERO-CF64k/dataset.json")["tasks"] if r["task_id"]==task)
    path,=(ROOT/"dataset/libero_10").glob("*_"+prompt.replace(" ","_")+"_demo.hdf5")
    with patch.object(idm_book_data,"RAW",path):
        demo=Demo(number)
    bddl=ASSETS/"bddl_files/libero_10"/(path.name.removesuffix("_demo.hdf5")+".bddl")
    point=BASE/"ft_v3/action_expert_step_0450.pt"
    output=OUT
    if run is not None:
        history=read(run/"history.json")
        assert history["status"]=="complete" and history["best_step"]>0
        assert number=={5:11,7:14}[task]
        point=run/history["best_checkpoint"]
        output=run/"cross"
    policy=TrainedBookPolicy(point)
    env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=128,camera_widths=128,control_freq=20,ignore_done=True)
    env.seed(173)
    env.reset()
    try:
        start_demo(env,demo)
        env.step(demo.actions[0])
        obs=env.set_init_state(demo.states[1])
        m=env.sim.model
        d=env.sim.data._data
        target_geoms={name:{m.geom_name2id(g) for g in env.env.objects_dict[name].contact_geoms} for name in TARGETS[task]}
        supports={i for i in range(m.ngeom) if any(s in (str(m.geom_id2name(i))+str(m.body_id2name(m.geom_bodyid[i]))).lower() for s in ("table","arena"))}
        gripper=env.robots[0].gripper.important_geoms
        sides={m.geom_name2id(g):side for side in ("right","left") for g in gripper[side+"_fingerpad"]}
        ids={name:env.env.obj_body_id[name] for name in target_geoms}
        origin={n:float(d.xpos[i,2]) for n,i in ids.items()}
        spans={n:[] for n in ids}
        lift={n:False for n in ids}
        peaks={n:0. for n in ids}
        ticks=[]
        def sample():
            result=original()
            contact=[(int(d.contact[i].geom1),int(d.contact[i].geom2)) for i in range(d.ncon)]
            row={}
            for n,geoms in target_geoms.items():
                others=[other for a,b in contact for g,other in ((a,b),(b,a)) if g in geoms]
                z=float(d.xpos[ids[n],2])-origin[n]
                row[n]=(z,not supports.isdisjoint(others),len({sides[g] for g in others if g in sides})==2)
            ticks.append(row)
            return result
        original=env.sim.step
        commands=[];widths=[];chunk_flags=[]
        initial_width=abs(np.diff(state8(obs)[-2:])[0])
        success=False
        aligned=demo.actions[1:]
        target_close=first_close(aligned)
        with patch.object(env.sim,"step",sample):
            for j in range(0,len(aligned),16):
                future=demo.future_views(j)
                z=policy.encode(cameras(obs),future)
                pred=policy.infer(z,state8(obs),"B2-FT",j//16)
                if j<32:
                    chunk_flags.append(dict(start=j,first_close=first_close(pred),truth_first_close=first_close(aligned[j:j+16]),
                                             false_close_steps=int(((pred[:,6]>0)&(aligned[j:j+16,6]<=0)).sum())))
                for a in pred[:min(16,len(aligned)-j)]:
                    ticks.clear()
                    obs,_,done,_=env.step(np.clip(a,-1,1))
                    assert len(ticks)==25
                    commands.append(a)
                    widths.append(float(abs(np.diff(state8(obs)[-2:])[0])))
                    for n in ids:
                        z,table,_=ticks[-1][n]
                        peaks[n]=max(peaks[n],z)
                        if z>=.02 and not table:
                            spans[n].append(any(t[n][0]>=.02 and not t[n][1] and t[n][2] for t in ticks))
                            if len(spans[n])>=3 and any(spans[n]): lift[n]=True
                        else: spans[n]=[]
                    success=success or bool(env.check_success())
                    if done: break
                if done: break
        peak=float(initial_width);narrow=0;physical=None
        for i,width in enumerate(widths):
            peak=max(peak,width)
            narrow=narrow+1 if peak-width>=.002 else 0
            if narrow>=2: physical=i-1;break
        report=dict(task=task,prompt=prompt,episode=number,stride=16,executed=len(commands),physics_hz=500,
                    first_two_chunks=chunk_flags,expert_first_command=target_close,model_first_command=first_close(np.stack(commands)),
                    first_physical_close=physical,objects_lifted=lift,max_height_m=peaks,task_success=success)
        report["checkpoint"]=str(point)
        write(f"task_{task}.json",report,output)
        print(report,flush=True)
    finally: env.close()


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("ledger","5","7"))
    ap.add_argument("--run",type=Path)
    args=ap.parse_args()
    mode=args.mode
    if mode=="ledger": val_ledger()
    else: rollout(int(mode),args.run)
