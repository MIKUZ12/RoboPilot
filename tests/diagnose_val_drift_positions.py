"""World end-effector drift from state-matched LIBERO control replay on locked Val."""
import argparse
import json
from pathlib import Path

import numpy as np

from idm_book_data import Demo, ROOT, write_json
from idm_book_sim import ContactTrace, make_env, start_demo, state8

BASE = ROOT / "experiments/idm-asymmetric-r1"
OLD = BASE / "val_causal_v2/handoff"
RUN = BASE / "val_spatial_drift_v2"
OUT = RUN / "timeline"
EPISODES = (14,22,43)
START = 3


def read(path):
    return json.loads(path.read_text())


def source_file(ep, group):
    if group == "expert":
        return OLD / group / f"sim_{ep}_expert.json"
    root = RUN if group == "stride_4" else OLD
    return root / group / f"sim_{ep}_v2.json"


def trace_one(demo, group):
    ep = demo.number
    cache = OUT / f"{group}_demo_{ep}.json"
    source = source_file(ep, group)
    saved = read(source)
    ref = read(source_file(ep,"expert"))
    close = ref["summary"]["first_physical_close"]
    # One post-control observation is needed for the physical closure control index.
    n = saved["steps"] if group=="stride_4" else close+1
    if group=="expert":
        n=close+1+15
    assert 45 < close+1 < saved["steps"] and saved["demo"] == ep
    if cache.is_file():
        cached=read(cache)
        if cached["last_obs_index"]>=n:
            return cached
    env = make_env()
    try:
        start_demo(env,demo)
        env.step(demo.actions[0])
        obs=env.set_init_state(demo.states[1])
        trace=ContactTrace(env)
        ee=[obs["robot0_eef_pos"].tolist()]
        book=[trace.data.xpos[trace.book_id].tolist()]
        errors=np.zeros(4)
        for chunk in saved["chunks"]:
            if len(ee) == n+1:
                break
            assert chunk["j"] == len(ee)-1
            errors[0]=max(errors[0],float(np.max(np.abs(state8(obs)-chunk["observed_state"]))))
            for action in chunk["actions"]:
                if len(ee)==n+1:
                    break
                j=len(ee)-1
                obs, *_=env.step(np.clip(action,-1.,1.))
                ee.append(obs["robot0_eef_pos"].tolist())
                b=trace.data.xpos[trace.book_id].copy()
                book.append(b.tolist())
                mid=np.mean([trace.data.geom_xpos[g] for g in trace.pad_side],axis=0)
                raw=saved["physical_trace"][j]
                errors[1]=max(errors[1], abs(abs(float(np.diff(obs["robot0_gripper_qpos"])[0]))-raw["width_m"]))
                errors[2]=max(errors[2], abs(float(b[2]-trace.start_z)-raw["lift_m"]))
                errors[3]=max(errors[3], float(np.max(np.abs((mid-b)-raw["pad_midpoint_minus_book_m"]))))
        assert np.max(errors)<1e-5 and len(ee)==n+1, (ep,group,errors,len(ee))
    finally:
        env.close()
    row=dict(episode=ep,group=group,source=str(source),expert_close_control=close,
             first_obs_index=0,last_obs_index=n,eef_world_m=ee,book_world_m=book,
             max_replay_errors=dict(zip(("chunk_boundary_state8","finger_width_m","book_z_m","pad_relative_book_m"),errors.tolist())))
    write_json(cache.name,row,OUT)
    print(ep,group,"verified",errors.tolist(),flush=True)
    return row


def nearest_on_path(point, curve, lo, hi):
    v=np.diff(curve[lo:hi+1],axis=0)
    origins=curve[lo:hi]
    sq=(v*v).sum(1)
    a=np.divide(((point-origins)*v).sum(1),sq,out=np.zeros_like(sq),where=sq>0).clip(0,1)
    residual=point-(origins+a[:,None]*v)
    i=np.argmin(np.linalg.norm(residual,axis=1))
    return dict(reference_obs=float(lo+i+a[i]),residual_xyz_cm=residual[i].tolist(),
                residual_xy_cm=float(np.linalg.norm(residual[i,:2])),residual_3d_cm=float(np.linalg.norm(residual[i])))


def summarize():
    results = []
    for ep in EPISODES:
        ref=read(OUT/f"expert_demo_{ep}.json")
        ref_ee=100*np.array(ref["eef_world_m"])
        end=ref["expert_close_control"]+1
        for s in (16,8,4):
            path=OUT/f"stride_{s}_demo_{ep}.json"
            if not path.is_file():
                continue
            pred=read(path)
            cur=100*np.array(pred["eef_world_m"])
            assert np.max(abs(cur[:START+1]-ref_ee[:START+1])) < 1e-4
            rows=[]
            for label,t in (("t15",15),("t30",30),("t45",45),("last15_start",end-15),("expert_physical_close",end)):
                delta=cur[t]-ref_ee[t]
                displacement=ref_ee[t]-ref_ee[START]
                tangent=ref_ee[min(end,t+2)]-ref_ee[max(START,t-2)]
                tangent/=np.linalg.norm(tangent)
                along=float(delta@tangent)
                near=nearest_on_path(cur[t],ref_ee,max(START,t-15),min(end,t+15))
                near["relative_steps"]=near["reference_obs"]-t
                full=nearest_on_path(cur[t],ref_ee,START,end)
                full["relative_steps"]=full["reference_obs"]-t
                # At closure this alternative includes the first 15 post-onset expert controls.
                both=nearest_on_path(cur[t],ref_ee,max(START,t-15),t+15)
                both["relative_steps"]=both["reference_obs"]-t
                rows.append(dict(event=label,obs=t,post_control_index=t-1,
                    dx_cm=float(delta[0]),dy_cm=float(delta[1]),dz_cm=float(delta[2]),xy_cm=float(np.linalg.norm(delta[:2])),
                    error3d_cm=float(np.linalg.norm(delta)),along_local_tangent_cm=along,
                    orthogonal_to_local_tangent_cm=float(np.linalg.norm(delta-along*tangent)),
                    net_3d_expert_direction_ratio=float((cur[t]-cur[START])@displacement/(displacement@displacement)),
                    nearest_local_3d=near,nearest_entire_approach_3d=full,
                    nearest_symmetric_3d_including_postclosure=both))
            results.append(dict(episode=ep,stride=s,expert_close_control=end-1,measurements=rows))
    report=dict(units="centimeters",body="world robot0_eef_pos observation",
        timing="obs[t] follows t actions since recorded obs[0]. Physical onset is the first narrowing control j and is sampled at resulting obs[j+1].",
        deltas="Model minus expert replay position at matched observation time. Each episode shares a physically identical 3-control expert prefix.",
        phase_check="Nearest continuous point on the expert EEF world XYZ polyline. Local search covers ±15 controls, bounded by handoff and expert onset. Full search covers entire approach. The symmetric sensitivity includes up to 15 expert control steps after onset, allowing a post-grasp change of direction. No fitted rollout or phase-corrected control.",
        ratio="Projection of actual model net motion onto the expert net direction divided by expert net distance since handoff.",
        results=results)
    name="summary.json" if len(results)==9 else "available_16_8.json"
    write_json(name,report,OUT)
    print(name,len(results),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=("prior","stride_4","summary"))
    p.add_argument("episode",type=int,choices=EPISODES,nargs="?")
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.group=="summary":
        summarize()
    else:
        if args.episode is None:
            p.error("A locked Val episode is required.")
        val=read(BASE/"zero_diagnosis/panel/independent_val.json")
        assert EPISODES==tuple(sorted({x["episode"] for x in val["windows"]}))
        demo=Demo(args.episode)
        for g in (("expert","stride_16","stride_8") if args.group=="prior" else ("stride_4",)):
            trace_one(demo,g)
