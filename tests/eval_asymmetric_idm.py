"""Paired original book rollouts and real same-initial-state external-video swaps."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from idm_book_contact_replay import replay
from idm_book_data import Demo, ROOT, VIEWS, first_close, write_json
from idm_book_policy import FrozenIDM
from idm_book_sim import cameras, make_env, start_demo, state8
from run_idm_book import offline, rollout

sys.path.insert(0,str(ROOT/"code/OpenWAM/scripts"))
from finetune_asymmetric_libero_idm import AsymmetricIDM


class TrainedBookPolicy:
    def __init__(self,point):
        self.model=AsymmetricIDM(ROOT/"ckpt/OpenWAM-IDM-Mixed-CF64k")
        self.step=self.model.load_expert(point)
        self.model.pipeline.eval().requires_grad_(False)

    def encode(self,current,future):
        # Native renderer rows and original HDF5 rows have the same convention.
        return self.model.encode({k:np.ascontiguousarray(np.concatenate([current[k][None],future[k]])[:,::-1])
                                  for k in VIEWS})

    def infer(self,latents,state,arm,chunk=0):
        return self.model.infer(latents,state,chunk)


def future_from_sim(demo,actions):
    env=make_env()
    try:
        start_demo(env,demo)
        env.step(demo.actions[0])
        obs=env.set_init_state(demo.states[1])
        current={k:v.copy() for k,v in cameras(obs).items()}
        state=state8(obs)
        external=[]
        fingers=[]
        positions=[]
        sim_states=[]
        for command in actions:
            obs,*_=env.step(command)
            external.append(cameras(obs)[VIEWS[0]].copy())
            fingers.append(state8(obs)[-2:].tolist())
            positions.append(state8(obs)[:3].copy())
            sim_states.append(env.get_sim_state().copy())
        return current,state,np.stack(external),positions[-1]-state[:3],fingers,np.stack(positions),np.stack(sim_states)
    finally:
        env.close()


def cosine(a,b):
    norm=np.linalg.norm(a)*np.linalg.norm(b)
    if norm < 1e-8:
        raise ValueError("A direction in the paired motion probe has zero length.")
    return float(np.dot(a,b)/norm)


def matched_finger_frames(demo, open_branch, close_branch):
    """Render both futures from the same physical arm, scene and camera poses."""
    env=make_env()
    try:
        start_demo(env,demo)
        # robosuite flattens time, qpos, qvel. Only the two finger qpos change.
        addr=1+np.array(env.robots[0]._ref_gripper_joint_pos_indexes,dtype=int)
        assert addr.shape==(2,)
        frames=[[],[]]
        xyz_differences=[]
        for reference,closing_state in zip(open_branch[6],close_branch[6],strict=True):
            # Both qpos values must be from the same MuJoCo integration instant.
            # The public sensor observation is sampled on a separate clock.
            alternate=reference.copy()
            alternate[addr]=closing_state[addr]
            pos=[]
            for seq,pose in zip(frames,(reference,alternate),strict=True):
                obs=env.set_init_state(pose)
                seq.append(cameras(obs)[VIEWS[0]].copy())
                pos.append(state8(obs)[:3])
            xyz_differences.append(float(np.linalg.norm(pos[1]-pos[0])))
        delta=max(xyz_differences)
        assert delta<=1e-7
        return [np.stack(x) for x in frames],delta
    finally:
        env.close()


def counterfactual(policy,demo,out,*,gripper_only=False,translation_only=False):
    original=demo.actions[1:17].copy()
    assert np.all(original[:,6]<0)
    alternate=original.copy()
    if not gripper_only:
        alternate[:,:3]*=-1
    if not translation_only:
        alternate[4:,6]=1
    a=future_from_sim(demo,original)
    b=future_from_sim(demo,alternate)
    assert np.array_equal(a[1],b[1]) and all(np.array_equal(a[0][k],b[0][k]) for k in VIEWS)
    external=[a[2],b[2]]
    if gripper_only:
        external,match_delta=matched_finger_frames(demo,a,b)
    wrist=np.repeat(a[0][VIEWS[1]][None],16,axis=0)
    preds=[]
    codes=[]
    for frames in external:
        latent=policy.encode(a[0],{VIEWS[0]:frames,VIEWS[1]:wrist})
        codes.append(latent.detach())
        preds.append(policy.infer(latent,a[1],"B2-FT",0))
    latent_delta=(codes[0]-codes[1]).abs()
    half=latent_delta.shape[-1]//2
    directions=[pred[:,:3].sum(axis=0) for pred in preds]
    measured=[a[3],a[3] if gripper_only else b[3]]
    matrix=[[cosine(direction,reference) for reference in measured] for direction in directions]
    closes=[first_close(p) for p in preds]
    second_name="future_gripper_only" if gripper_only else "future_reversed"
    raw=dict(physical_external_open=a[2],physical_external_alternative=b[2],
             physical_xyz=np.stack([a[5],b[5]])) if gripper_only else {}
    np.savez_compressed(out/f"probe_{demo.number}.npz",current_external=a[0][VIEWS[0]],current_wrist=a[0][VIEWS[1]],
                        state=a[1],future_expert=external[0],true_actions=np.stack([original,alternate]),
                        predicted_actions=np.stack(preds),**{second_name:external[1]},**raw)
    result=dict(demo=demo.number,seed=173,current_pixel_max_diff=0,current_state_max_diff=0,
                external_video_mae=float(np.abs(external[0].astype(float)-external[1]).mean()),
                latent_current_max_difference=float(latent_delta[:,:,:1].max()),
                latent_future_external_max_difference=float(latent_delta[:,:,1:,:,:half].max()),
                latent_future_wrist_max_difference=float(latent_delta[:,:,1:,:,half:].max()),
                measured_displacements_m=[v.tolist() for v in measured],
                measured_direction_cosine=cosine(*measured),predicted_direction_cosine=cosine(*directions),
                predicted_versus_measured_cosines=matrix,predicted_displacement_commands=[x.tolist() for x in directions],
                reference_first_close=[first_close(original),first_close(alternate)],predicted_first_close=closes,
                gripper_mean_steps_4_to_15=[float(p[4:,6].mean()) for p in preds],
                physical_finger_widths_m=[[float(abs(x[0]-x[1])) for x in br[4]] for br in (a,b)],
                follows_both_directions=all(matrix[i][i]>max(0.,matrix[i][1-i]) for i in (0,1)),
                follows_gripper_transition=closes[0] is None and closes[1] is not None)
    if gripper_only:
        assert np.array_equal(original[:,:6],alternate[:,:6])
        result.pop("follows_both_directions")
        result.update(intervention="identical arm and scene poses in both images; physically measured finger joints, alternate closes at step 4",
                      unmatched_physics_displacements_m=[a[3].tolist(),b[3].tolist()],
                      arm_command_max_difference=float(abs(original[:,:6]-alternate[:,:6]).max()),
                      simulated_endpoint_difference_mm=float(1000*np.linalg.norm(a[3]-b[3])),
                      unmatched_physics_max_path_difference_mm=float(1000*np.linalg.norm(a[5]-b[5],axis=1).max()),
                      matched_render_max_path_difference_mm=float(1000*match_delta),
                      closure_offset=None if closes[1] is None else int(closes[1])-4,
                      gripper_mae_each=[float(np.abs(p[:,6]-q[:,6]).mean()) for p,q in zip(preds,(original,alternate))],
                      follows_gripper_contrast=bool(closes[0] is None and closes[1] is not None and
                                                    preds[1][4:,6].mean()>preds[0][4:,6].mean()))
    if translation_only:
        assert np.array_equal(original[:,3:],alternate[:,3:])
        result.pop("follows_gripper_transition")
        result.update(intervention="reverse XYZ only; identical rotation and gripper commands",
                      nontranslation_command_max_difference=float(abs(original[:,3:]-alternate[:,3:]).max()),
                      keeps_both_grippers_open=closes==[None,None])
    write_json(f"probe_{demo.number}.json",result,out)
    print("COUNTERFACTUAL",demo.number,matrix,closes,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=("expert","A","B2","B2-FT","B2-FT-8","probe","probe-translation","probe-gripper","paired-eval"))
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--demos",type=int,nargs="+",choices=(0,1,2,3))
    args=parser.parse_args()
    history=json.loads((args.run/"history.json").read_text())
    assert history["status"]=="complete" and (history["best_step"]>0 or
        history.get("selection_status")=="only_initial_noncollapsed_all_trained_checkpoints_degenerate")
    manifest=json.loads((args.run/"protocol.json").read_text())["manifest"]
    ids=json.loads(Path(manifest).read_text())["test_rollout_experts"]
    assert ids==[[9,0],[9,1],[9,2],[9,3]]
    if args.demos:
        ids=[row for row in ids if row[1] in args.demos]
    torch.set_num_threads(4)
    if args.arm=="expert":
        model=None
    elif args.arm in ("A","B2"):
        model=FrozenIDM()
    else:
        model=TrainedBookPolicy(args.run/history["best_checkpoint"])
        assert model.step==history["best_step"]
    arms=("B2-FT","probe-translation","probe-gripper") if args.arm=="paired-eval" else (args.arm,)
    for arm in arms:
        out=args.run/"test"/arm
        out.mkdir(parents=True,exist_ok=True)
        stride=8 if arm=="B2-FT-8" else 16
        for _,i in ids:
            demo=Demo(i)
            if arm in ("probe","probe-gripper","probe-translation"):
                if not (out/f"probe_{i}.json").exists():
                    counterfactual(model,demo,out,gripper_only=arm=="probe-gripper",translation_only=arm=="probe-translation")
                continue
            if model is not None and not (out/f"offline_{i}.json").exists():
                offline(model,demo,1,arms=(arm,),directory=out,execution_steps=stride)
            if not (out/f"sim_{i}_{arm}.json").exists():
                rollout(model,demo,arm,1,directory=out,execution_steps=stride)
            if not (out/f"contact_{i}_{arm}.json").exists():
                replay(demo,arm,directory=out)


if __name__=="__main__":
    main()
