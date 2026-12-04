"""Frozen-checkpoint equivalence and one backward diagnostic, without an optimizer."""
from contextlib import contextmanager, ExitStack
import argparse
import json
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from open_wam.models.common.flow_supervision import masked_video_flow_match_loss
from open_wam.models.policy_variants import PolicyTrainBatch
from open_wam.models.policy_variants.dual_expert import batch_execution, dual_stream_execution

from idm_book_data import Demo, ROOT, SEED, VIEWS, write_json
from open_wam.evals.libero_policy_runtime import load_libero_policy_runtime
from run_vta_val_baseline import block, expert_obs, load_pair, OUT, PROMPT, check_val, producer_options


class TrajectoryInjector(nn.Module):
    def __init__(self,in_channels=4,hidden=32):
        super().__init__()
        self.features=nn.Sequential(nn.Conv3d(in_channels,hidden,(1,3,3),padding=(0,1,1)),nn.SiLU())
        self.output=nn.Conv3d(hidden,48,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,tracks):
        if tracks.ndim!=5 or tracks.shape[1]!=self.features[0].in_channels or tracks.shape[2:]!=(4,8,8):
            raise ValueError(f"Unexpected heatmap shape {tuple(tracks.shape)}")
        return self.output(self.features(tracks))

    @staticmethod
    def apply_external(noisy,residual):
        if noisy.ndim!=5 or noisy.shape[1]!=48 or noisy.shape[2]<5 or noisy.shape[-2:]!=(8,16):
            raise ValueError(f"Unexpected packed camera shape {tuple(noisy.shape)}")
        if residual.shape!=(noisy.shape[0],48,4,8,8):
            raise ValueError(f"Unexpected residual shape {tuple(residual.shape)}")
        future=noisy[:,:,-4:]
        external,wrist=future.chunk(2,dim=-1)
        future=torch.cat((external+residual.to(external),wrist),dim=-1)
        return torch.cat((noisy[:,:,:-4],future),dim=2)


def project_trajectory(demo,t,device):
    path=ROOT/"experiments/idm-asymmetric-r1/val_geometry_generation/conditions/geometry.json"
    cam=json.loads(path.read_text())
    points=demo.proprio[t+1:t+17,:3]-np.array(cam["position_world_m"])
    xy=points @ np.array([cam["image_right_world"],cam["image_down_world"]]).T
    z=points @ np.array(cam["depth_forward_world"])
    uv=cam["pixel_center_128"]+cam["focal_px_128"]*xy/z[:,None]
    assert uv.shape==(16,2) and (z>0).all()
    centers=torch.tensor((uv+.5)/16-.5,device=device,dtype=torch.float32).reshape(4,4,2)
    v,u=torch.meshgrid(torch.arange(8,device=device),torch.arange(8,device=device),indexing="ij")
    grid=torch.stack((u,v),dim=-1)
    heat=torch.exp(-((centers[:,:,None,None,:]-grid).square().sum(dim=-1))/(2*.7**2))
    return heat.transpose(0,1)[None].contiguous(),uv


@contextmanager
def inject(module,heat,producer_tower):
    original=dual_stream_execution.prepare_packed_video_inputs
    stats={"calls":0,"bypassed_other_tower":0}
    def prepared(**kw):
        if kw["visual_tower"] is not producer_tower:
            stats["bypassed_other_tower"]+=1
            return original(**kw)
        noisy=kw["noisy_video_latents"]
        changed=module.apply_external(noisy,module(heat))
        if stats["calls"]==0:
            with torch.no_grad():
                stats["current_max"]=float((changed[:,:,:-4]-noisy[:,:,:-4]).abs().max())
                stats["wrist_max"]=float((changed[:,:,:,:,8:]-noisy[:,:,:,:,8:]).abs().max())
                assert stats["current_max"]==stats["wrist_max"]==0
        stats["calls"]+=1
        return original(**{**kw,"noisy_video_latents":changed})
    with ExitStack() as stack:
        for owner in (dual_stream_execution,batch_execution):
            stack.enter_context(patch.object(owner,"prepare_packed_video_inputs",prepared))
        yield stats


def video_backward(rt,module,demo):
    pipe=rt.pipeline
    dev=rt.runtime_device
    # The released training path requires a history block before the supervised block.
    heat,_=project_trajectory(demo,16,dev)
    with torch.no_grad():
        cameras={n:torch.from_numpy(np.ascontiguousarray(demo.images[k][:33,::-1]))
                 for n,k in zip(rt.config.data.camera_names,VIEWS,strict=True)}
        cb=pipe.canonicalize(cameras)
        assets=pipe.visual_tower.frontend.reference_assets
        z=assets.encode_video(cb.video.to(dev),placements=cb.placements,reset_cache=True).detach().clone()
        i0=assets.encode_video(cb.video[:,:,:1].to(dev),placements=cb.placements,reset_cache=True).detach().clone()
        text=assets.encode_text((PROMPT,),device=dev,dtype=torch.bfloat16).detach().clone()
    acts=torch.as_tensor(demo.actions[1:33],device=dev,dtype=torch.float32)[None]
    q=torch.tensor(demo.proprio[0],device=dev)[None,None]
    context=torch.tensor(demo.proprio[:32:4],device=dev)[None]
    meta=dict(sampled_chunk_size=4,sampled_window_size=30,loss_frame_start=4,loss_frame_end=8)
    b=PolicyTrainBatch(actions=acts,action_mask=torch.ones_like(acts),state=q,
        extra=dict(condition_latents=i0,metadata=meta,task_text=(PROMPT,),proprio_context_frames=context))
    torch.manual_seed(SEED)
    pipe.train()
    with inject(module,heat,pipe.visual_tower) as path,torch.enable_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
        out=pipe.forward_train_from_latents(z[:,:,1:],b,text_context=text)
        art=out.policy_output.decoder_artifacts.payload.video
        assert art is not None and path["calls"]>0
        loss=masked_video_flow_match_loss(flow_pred=art.flow_pred,targets=art.targets,timesteps=art.timesteps,
                                        scheduler=art.scheduler,future_loss_mask=art.future_loss_mask)
    loss.backward()
    grad=module.output.weight.grad
    assert torch.isfinite(loss) and grad is not None and grad.isfinite().all() and grad.abs().max()>0
    assert not any(p.grad is not None for p in pipe.parameters())
    return dict(video_flow_loss=float(loss.detach()),weight_grad_max=float(grad.abs().max()),
                weight_grad_l2=float(grad.norm()),weight_grad_nonzero=int(grad.count_nonzero()),
                grad_elements=grad.numel(),train_path_calls=path["calls"],
                train_current_residual_max=path["current_max"],train_wrist_residual_max=path["wrist_max"],
                loss_mask=art.future_loss_mask.flatten().detach().cpu().tolist(),gradient_target_obs=[17,32],optimizer_steps=0)


def checks(pair=None,gradient_only=False):
    check_val(14)
    if gradient_only:
        rt=load_libero_policy_runtime(producer_options())
        rt.pipeline.eval().requires_grad_(False)
    else:
        rt,comp=pair if pair else load_pair()
    demo=Demo(14);t=0; dev=rt.runtime_device
    heat,uv=project_trajectory(demo,t,dev)
    torch.manual_seed(SEED)
    module=TrajectoryInjector().to(dev)
    assert not torch.count_nonzero(module.output.weight) and not torch.count_nonzero(module.output.bias)
    if gradient_only:
        result=json.loads((OUT/"zero_forward.json").read_text())
        assert result["latent_max_difference"]<=result["tolerance"] and result["inference_calls"]>0
        result.update(video_backward(rt,module,demo))
        write_json("zero_test.json",result,OUT)
        print("ZERO_GRADIENT",result,flush=True)
        return
    with torch.no_grad():
        base=torch.randn((1,48,5,8,16),device=dev)
        unit=torch.ones((1,48,4,8,8),device=dev)
        delta=module.apply_external(torch.zeros_like(base),unit)
        assert delta[:,:,:1].abs().max()==0 and delta[:,:,:,:,8:].abs().max()==0
        assert torch.equal(delta[:,:,1:,:,:8],unit)
    obs=expert_obs(demo,t)
    before=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with sdpa_kernel(SDPBackend.MATH):
            a=block(rt,comp,14,"text",obs)
            with inject(module,heat,rt.pipeline.visual_tower) as hook:
                b=block(rt,comp,14,"text",obs)
        diff=float((a["pred"]-b["pred"]).abs().max())
        assert hook["calls"]>0 and diff<=1e-6
    finally:
        torch.use_deterministic_algorithms(before)
    result=dict(seed=SEED,demo=14,t=t,projected_uv=uv.tolist(),heat_shape=list(heat.shape),
                parameters=sum(p.numel() for p in module.parameters()),latent_max_difference=diff,
                inference_calls=hook["calls"],bypassed_other_tower=hook["bypassed_other_tower"],
                tolerance=1e-6,math_sdpa=True,bytewise_equal=torch.equal(a["pred"],b["pred"]),
                action_max_difference=float(np.abs(a["actions"]-b["actions"]).max()),
                nonzero_control_protected_current_max=0,nonzero_control_protected_wrist_max=0,
                clean_copy="unchanged original keyword argument")
    write_json("zero_forward.json",result,OUT)
    result.update(video_backward(rt,module,demo))
    write_json("zero_test.json",result,OUT)
    print("ZERO_TEST",result,flush=True)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--gradient-only",action="store_true")
    checks(gradient_only=args.parse_args().gradient_only)
