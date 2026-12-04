"""Closed-loop expert-to-IDM handoff at observation 3 of the locked book Val panel."""

import argparse
import json

import numpy as np
import torch

from eval_asymmetric_idm import TrainedBookPolicy
from idm_book_contact_replay import replay
from idm_book_data import Demo, HORIZON, ROOT, SEED, first_close, write_json
from idm_book_sim import ContactTrace, cameras, make_env, start_demo, state8
from run_idm_book import rollout


BASE = ROOT / "experiments/idm-asymmetric-r1"
OUT = BASE / "val_causal_v2/handoff"
POINT = BASE / "ft_v2/action_expert_step_1100.pt"
V3_POINT = BASE / "ft_v3/action_expert_step_0450.pt"
START = 3


def live_handoff(policy, demo, stride, directory, arm="v2"):
    env = make_env()
    try:
        start_demo(env, demo)
        env.step(demo.actions[0])
        obs = env.set_init_state(demo.states[1])  # HDF5 obs[0] is post actions[0].
        start = state8(obs)
        trace = ContactTrace(env)
        commands = []
        chunks = []
        eef_world_m = [obs["robot0_eef_pos"].copy().tolist()] if arm=="v3" else None
        alignments = []
        for j in [0, *range(START, demo.length-1, stride)]:
            q = state8(obs)
            if j in (0, START):
                alignments.append(dict(t=j, proprio_abs_error=np.abs(q-demo.proprio[j]).tolist(),
                    camera_mae={k:float(np.abs(im.astype(float)-demo.images[k][j]).mean())
                                for k,im in cameras(obs).items()}))
            if j == 0:
                actions = demo.actions[1:START+1]
            else:
                latent = policy.encode(cameras(obs), demo.future_views(j))
                plan = policy.infer(latent, q, "B2-FT", j//HORIZON)
                actions = plan[:stride]
            actions = actions[:demo.length-1-j]
            chunks.append(dict(j=j, observed_state=q.tolist(), actions=actions.tolist(),
                               source="expert" if j==0 else arm))
            if arm=="v3" and j:
                assert plan.shape==(HORIZON,7)
                chunks[-1]["full_gripper_plan"]=plan[:,6].tolist()
            for action in actions:
                obs,reward,done,_ = env.step(np.clip(action,-1,1))
                commands.append(action)
                if eef_world_m is not None:
                    eef_world_m.append(obs["robot0_eef_pos"].copy().tolist())
                trace.record(state8(obs),reward,env.check_success())
                if done:
                    break
            if arm=="v3":
                chunks[-1]["executed_steps"] = len(commands)-j
                chunks[-1]["actions"] = chunks[-1]["actions"][:len(commands)-j]
            if done:
                break
        assert len(commands)>=START+16
        result = dict(demo=demo.number,arm=arm,steps=len(commands),initial_state=start.tolist(),
                      summary=trace.summary(float(abs(start[-2]-start[-1]))),chunks=chunks,
                      physical_trace=trace.rows,alignment=alignments)
        if eef_world_m is not None:
            result["eef_world_m"]=eef_world_m
            assert len(eef_world_m)==len(commands)+1
        write_json(f"sim_{demo.number}_{arm}.json", result, directory)
    finally:
        env.close()


def outcome(demo, arm, directory):
    sim = json.loads((directory/f"sim_{demo.number}_{arm}.json").read_text())
    contact = json.loads((directory/f"contact_{demo.number}_{arm}.json").read_text())
    commands = np.concatenate([np.asarray(c["actions"]) for c in sim["chunks"]])[:sim["steps"]]
    first = first_close(commands)
    close = sim["summary"]["first_physical_close"]
    gt = first_close(demo.actions[1:])
    segment = commands[START:START+16,6]
    initial_open_errors = int((segment>0).sum())
    assert (demo.actions[START+1:START+17,6]<0).all()
    assert contact["total_native_ticks"]==25*sim["steps"]
    return dict(first_command=first, first_physical_close=close, expert_first_command=gt,
                handoff_first_command=float(segment[0]),false_close_first_16=initial_open_errors,
                first_finger=next((i for i,x in enumerate(contact["per_control"]) if x["any_finger"]),None),
                first_bilateral=contact["first_bilateral"],grasp=contact["grasped"],
                max_height_cm=100*sim["summary"]["max_lift_m"],placed=sim["summary"]["task_success"],
                collision=contact["collision"],peak_force_n=contact["peak_obstacle_n"],
                close_pad_to_book_cm=None if close is None else 100*float(np.linalg.norm(
                    sim["physical_trace"][close]["pad_midpoint_minus_book_m"])),
                total_native_ticks=contact["total_native_ticks"],control_steps=sim["steps"],
                live_replay_max_state_error=contact["max_state_difference"])


def run_case(policy, demo, stride, arm="v2"):
    root=BASE/"val_v3_handoff" if arm=="v3" else BASE/"val_spatial_drift_v2" if stride==4 else OUT
    directory = root/f"stride_{stride}"
    directory.mkdir(parents=True,exist_ok=True)
    if not (directory/f"sim_{demo.number}_{arm}.json").exists():
        live_handoff(policy,demo,stride,directory,arm)
    if not (directory/f"contact_{demo.number}_{arm}.json").exists():
        replay(demo,arm,directory)
    measured = outcome(demo,arm,directory)
    data=dict(demo=demo.number,stride=stride,seed=SEED,seed_index="absolute t//16",checkpoint=str(V3_POINT if arm=="v3" else POINT),
              expert_prefix_hdf5_action_indices=[1,2,3],handoff_t=START,model=measured)
    write_json(f"result_{demo.number}.json",data,directory)
    print("VAL_HANDOFF",demo.number,stride,measured,flush=True)


def build_summary():
    def read(path):
        return json.loads(path.read_text())
    rows=[]
    for demo in (14,22,43):
        expert=read(OUT/"expert"/f"result_{demo}.json")
        for stride in (16,8):
            directory=OUT/f"stride_{stride}"
            measured=read(directory/f"result_{demo}.json")["model"]
            sim=read(directory/f"sim_{demo}_v2.json")
            anchor=sim["alignment"][-1]
            assert anchor["t"]==START and measured["live_replay_max_state_error"]<1e-5
            ref=read(OUT/"expert"/f"sim_{demo}_expert.json")["physical_trace"]
            compare={}
            for marker in ("first_physical_close","first_command"):
                first=measured[marker]
                if first is None:
                    continue
                ours=sim["physical_trace"][first]["pad_midpoint_minus_book_m"]
                target=ref[first]["pad_midpoint_minus_book_m"]
                compare[marker]=dict(at_model_close_step=first,model_pad_minus_book_cm=(100*np.array(ours)).tolist(),
                                     expert_pad_minus_book_cm=(100*np.array(target)).tolist())
            rows.append(dict(demo=demo,stride=stride,model=measured,expert=expert,
                             paired_close_geometry=compare,live_t3_vs_hdf5=anchor))
    write_json("summary.json",dict(split="fixed Val",model="v2 step 1100",controls_per_second=20,
               physics_hz=500,expert_controls_before_handoff=3,rows=rows),OUT)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--summarize",action="store_true")
    parser.add_argument("--model",choices=("v2","v3"),default="v2")
    parser.add_argument("--demos",type=int,nargs="+",choices=(14,22,43))
    parser.add_argument("--stride",type=int,choices=(4,8,16))
    args=parser.parse_args()
    if args.summarize:
        build_summary()
        raise SystemExit(0)
    if not args.demos or not args.stride:
        parser.error("rollout requires --demos and --stride")
    manifest=json.loads((BASE/"zero_diagnosis/panel/independent_val.json").read_text())
    allowed={w["episode"] for w in manifest["windows"] if w["kind"]=="val_far"}
    assert allowed=={14,22,43}
    torch.set_num_threads(4)
    policy=TrainedBookPolicy(V3_POINT if args.model=="v3" else POINT)
    if args.model=="v3":
        assert policy.step==450 and policy.model.adapter_spec=={"first_block":15,"rank":8}
    else:
        assert policy.step==1100
    expert=OUT/"expert"
    expert.mkdir(parents=True,exist_ok=True)
    for i in args.demos:
        demo=Demo(i)
        run_case(policy,demo,args.stride,args.model)
        if args.stride!=16 or args.model=="v3":
            continue
        if not (expert/f"sim_{i}_expert.json").exists():
            rollout(None,demo,"expert",1,directory=expert)
        if not (expert/f"contact_{i}_expert.json").exists():
            replay(demo,"expert",expert)
        write_json(f"result_{i}.json",outcome(demo,"expert",expert),expert)
