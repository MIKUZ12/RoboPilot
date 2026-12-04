"""Compare frozen-model activations for exactly matched finger interventions."""
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import csv
import json
import numpy as np
import torch
from idm_book_data import VIEWS
from open_wam.models.action_decoders import video_conditioned_expert as action_ops

LAYERS=(1,7,14,16,22,29,30)

def array(x):
    return x.detach().float().cpu().numpy().copy()

def metrics(left,right):
    x=np.asarray(left,dtype=np.float64)
    d=np.asarray(right,dtype=np.float64)-x
    nx=np.sum(x*x); nd=np.sum(d*d)
    return dict(n=x.size,max_abs=float(np.abs(d).max()),sum_abs=float(np.abs(d).sum()),
                mean_abs=float(np.abs(d).mean()),sum_squared=float(nd),base_squared=float(nx),
                relative_l2=float(np.sqrt(nd/nx)) if nx else None)

def region(frames,alternate):
    # Only the two finger poses differ between matched renders. Choose one union
    # rectangle per clip around the intervention support, plus four image pixels.
    changed=(frames!=alternate).any(axis=(0,3))
    ys,xs=np.where(changed)
    area=(max(0,int(ys.min())-4),min(128,int(ys.max())+5),
          max(0,int(xs.min())-4),min(128,int(xs.max())+5))
    return area

def traced_inference(policy,latent,state):
    variant=policy.model.pipeline.policy_variant
    expert=variant.action_expert
    head=expert.action_proj_out
    original_pre=expert.pre_dit
    original_linear=action_ops.linear_with_materialized_params
    table={}
    meta=dict(latent_shape=list(latent.shape))
    states=[];flows=[]
    columns=latent.shape[-1]//policy.model.pipeline.visual_tower.config.patch_size_w
    def input_tokens(**kw):
        states.append(array(kw["action_tokens"][0,4:20,6]))
        return original_pre(**kw)
    def linear(module,x):
        y=original_linear(module,x)
        if module is head:
            idx=len(flows)
            flows.append(array(y[0,4:20,6]))
            table[f"head_in_{idx:02}"]=array(x[0,4:20])
            table[f"head_flow_grip_{idx:02}"]=flows[-1]
        return y
    def capture(i):
        def hook(module,args,kwargs,result):
            video,act=result
            if len(states) in (1,10,20):
                table[f"action_L{i:02}_noise{len(states)-1:02}"]=array(act[0,4:20])
            if len(states)!=1:return
            cache=kwargs["token_cache"][0]
            ids=cache.computed_indices
            per_frame=cache.token_count//10
            assert per_frame*10==cache.token_count
            local=ids%(5*per_frame)
            present=(local>=per_frame)&((local%columns)<columns//2)
            # Keep video keys actually visible to the denoised future-action queries.
            mask=kwargs["action_attention_mask"][0,0,4:20,:len(ids)].any(0)
            selected=present&mask
            if i==1:
                meta.update(columns=int(columns),tokens_per_view_frame=int(per_frame//2),
                            video_visible_future_indices=ids[selected].tolist(),
                            packed_video_length=cache.token_count)
                table["video_L00"]=array(args[0][0,ids[selected]])
            assert selected.sum()==4*per_frame//2, (ids.tolist(),mask.tolist(),per_frame,columns)
            table[f"video_L{i:02}"]=array(video[0,ids[selected]])
            if i in (1,14,22,30):
                table[f"video_key_L{i:02}"]=array(cache._key[0,:,selected])
                table[f"video_value_L{i:02}"]=array(cache._value[0,:,selected])
        return hook
    with ExitStack() as stack:
        stack.enter_context(patch.object(expert,"pre_dit",side_effect=input_tokens))
        stack.enter_context(patch.object(action_ops,"linear_with_materialized_params",side_effect=linear))
        for i in LAYERS:
            handle=variant.packed_block_stack.packed_blocks[i-1].register_forward_hook(capture(i),with_kwargs=True)
            stack.callback(handle.remove)
        pred=policy.infer(latent,state,"B2-FT",0)
    assert len(states)==len(flows)==20
    table["actions"]=pred
    table["gripper_command"]=pred[:,6]
    states.append(pred[:,6])
    return table,meta,np.array(states),np.array(flows)

def pool(rows):
    summary=[]
    for name in sorted(set(r["name"] for r in rows)):
        bucket=[r for r in rows if r["name"]==name]
        a=sum(r["sum_abs"] for r in bucket)
        x=sum(r["base_squared"] for r in bucket)
        d=sum(r["sum_squared"] for r in bucket)
        summary.append(dict(name=name,pairs=len(bucket),max_abs=max(r["max_abs"] for r in bucket),
                            mean_abs=a/sum(r["n"] for r in bucket),relative_l2=(d/x)**.5 if x else None))
    return summary

def trace_pairs(policy,base,out,probe="gripper",versions=("v2","v3")):
    with torch.inference_mode():
        for version,step in (("v2",1100),("v3",450)):
            if version not in versions:
                continue
            if version=="v3" and policy.step!=step:
                assert policy.model.load_expert(base/"ft_v3/action_expert_step_0450.pt")==step
                policy.model.pipeline.eval().requires_grad_(False)
            rows=[];records=[]
            for demo in range(4):
                with np.load(base/f"ft_{version}/test/probe-{probe}/probe_{demo}.npz") as n:
                    ext=[n["future_expert"],n["future_gripper_only" if probe=="gripper" else "future_reversed"]]
                    current={VIEWS[0]:n["current_external"],VIEWS[1]:n["current_wrist"]}
                    wrist=np.repeat(current[VIEWS[1]][None],16,axis=0)
                    encoded=[policy.encode(current,{VIEWS[0]:f,VIEWS[1]:wrist}) for f in ext]
                    latent=[array(z[:,:,1:,:,:z.shape[-1]//2]) for z in encoded]
                    y0,y1,x0,x1=region(*ext)
                    crops=[z[:,y0:y1,x0:x1] for z in ext]
                    changed=np.any(ext[0]!=ext[1],axis=-1)
                    added={"rgb_global":ext,"latent":latent}
                    if probe=="gripper":
                        added["rgb_finger_roi"]=crops
                    parts=[traced_inference(policy,z,n["state"]) for z in encoded]
                    traced=[s[0] for s in parts]
                    state_traj=np.array([s[2] for s in parts]); flow_traj=np.array([s[3] for s in parts])
                    gripper_axis=array(policy.model.pipeline.policy_variant.action_expert.action_proj_out.weight[6]).astype(np.float64)
                    gripper_axis/=np.linalg.norm(gripper_axis)
                    axis_alignment={}
                    for idx in range(len(flow_traj[0])):
                        key=f"head_in_{idx:02}"
                        delta=traced[1][key].astype(np.float64)-traced[0][key]
                        norm=np.linalg.norm(delta,axis=1)
                        projection=delta@gripper_axis
                        axis_alignment[idx]=np.divide(projection,norm,out=np.zeros_like(norm),where=norm>0).tolist()
                        for branch in traced:
                            branch[f"grip_axis_hidden_{idx:02}"]=branch[key].astype(np.float64)@gripper_axis
                    parity=float(abs(np.stack([s["actions"] for s in traced])-n["predicted_actions"]).max())
                    for k,values in added.items():
                        for tab,val in zip(traced,values):tab[k]=val
                    for i in range(len(state_traj[0])):
                        for br in (0,1):traced[br][f"grip_state_{i:02}"]=state_traj[br,i]
                    for k in traced[0]:
                        rows.append(dict(model=version,demo=demo,name=k,**metrics(traced[0][k],traced[1][k])))
                    records.append(dict(demo=demo,geometry=parts[0][1],roi_y0y1x0x1=[y0,y1,x0,x1],
                                        changed_pixel_fraction=float(changed.mean()),action_parity_max=parity,
                                        denoise_gripper=state_traj.tolist(),gripper_flow=flow_traj.tolist(),
                                        hidden_delta_cosine_to_grip_head=axis_alignment))
                    assert parity<1e-5,parity
                    print(version,demo,"parity",parity,"geometry",parts[0][1],flush=True)
            for suffix,content in (("summary.json",pool(rows)),("demos.json",records)):
                (out/f"{version}_{suffix}").write_text(json.dumps(content,indent=1))
            with (out/f"{version}_activations.csv").open("w") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader();writer.writerows(rows)

def negative_seed_control(policy,base,out):
    """Select the first seed after 173 with a negative initial draw, before any prediction."""
    expert=policy.model.pipeline.policy_variant.action_expert
    original=expert.pre_dit
    selected=None
    candidates=[]
    records=[]
    class InitialDraw(Exception):
        pass
    for demo in range(4):
        with np.load(base/f"ft_v3/test/probe-gripper/probe_{demo}.npz") as n:
            current={VIEWS[0]:n["current_external"],VIEWS[1]:n["current_wrist"]}
            wrist=np.repeat(current[VIEWS[1]][None],16,axis=0)
            state=n["state"]
            latents=[policy.encode(current,{VIEWS[0]:n[key],VIEWS[1]:wrist})
                     for key in ("future_expert","future_gripper_only")]
        if selected is None:
            def initial_only(**kwargs):
                raise InitialDraw(float(kwargs["action_tokens"][0,4,6]))
            with patch.object(expert,"pre_dit",side_effect=initial_only):
                for seed in range(174,226):
                    try:
                        policy.model.infer(latents[0],state,seed=seed)
                    except InitialDraw as draw:
                        candidates.append((seed,draw.args[0]))
                        if draw.args[0]<0:
                            selected=seed
                            break
            assert selected is not None
        branches=[]
        for z in latents:
            trajectory=[]
            def record(**kwargs):
                trajectory.append(array(kwargs["action_tokens"][0,4:20,6]).tolist())
                return original(**kwargs)
            with patch.object(expert,"pre_dit",side_effect=record):
                pred=policy.model.infer(z,state,seed=selected)
            assert len(trajectory)==20 and trajectory[0][0]==candidates[-1][1]
            trajectory.append(pred[:,6].tolist())
            branches.append(trajectory)
        records.append(dict(demo=demo,denoise_gripper=branches))
        print("negative seed",selected,"demo",demo,"final", [b[-1][0] for b in branches],flush=True)
    (out/"v3_negative_seed.json").write_text(json.dumps(dict(candidates=candidates,seed=selected,demos=records),indent=1))


if __name__=="__main__":
    import argparse
    from eval_asymmetric_idm import ROOT, TrainedBookPolicy
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--translation-control",action="store_true")
    parser.add_argument("--negative-seed",action="store_true")
    args=parser.parse_args()
    base=ROOT/"experiments/idm-asymmetric-r1"
    torch.set_num_threads(4)
    if args.negative_seed:
        out=base/"zero_diagnosis/trace"
        policy=TrainedBookPolicy(base/"ft_v3/action_expert_step_0450.pt")
        negative_seed_control(policy,base,out)
    elif args.translation_control:
        out=base/"zero_diagnosis/trace/translation"
        out.mkdir(parents=True,exist_ok=True)
        model=TrainedBookPolicy(base/"ft_v3/action_expert_step_0450.pt")
        trace_pairs(model,base,out,probe="translation",versions=("v3",))
    else:
        out=base/"zero_diagnosis/trace"
        out.mkdir(parents=True,exist_ok=True)
        model=TrainedBookPolicy(base/"ft_v2/action_expert_step_1100.pt")
        trace_pairs(model,base,out)
