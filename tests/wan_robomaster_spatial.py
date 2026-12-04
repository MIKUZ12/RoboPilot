"""Test-scoped multilayer motion injection into noisy external Wan video tokens."""

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils import checkpoint

from open_wam.models.policy_variants.dual_expert import batch_execution, dual_stream_execution


LAYERS = tuple(range(0,30,2))
MODEL_WIDTH = 3072


@dataclass
class Motion:
    masks: torch.Tensor
    arm_uv: torch.Tensor
    obj_uv: torch.Tensor
    interacting: torch.Tensor


class SpatialInjector(nn.Module):
    def __init__(self, channels=24, width=64, layers=LAYERS):
        super().__init__()
        self.layers=tuple(layers)
        self.appearance=nn.Linear(48,channels)
        self.encoder=nn.Sequential(
            nn.Conv3d(4*(channels+2),width,(1,3,3),stride=(1,2,2),padding=(0,1,1)),
            nn.SiLU(),nn.Conv3d(width,width,3,padding=1),nn.SiLU())
        self.output=nn.ModuleList(nn.Linear(width,MODEL_WIDTH) for _ in self.layers)
        for projection in self.output:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(self, frame0, motion):
        assert frame0.ndim==4 and frame0.shape[1:]==(48,8,8)
        batch=frame0.shape[0]
        assert motion.masks.shape==(batch,2,128,128)
        assert motion.arm_uv.shape==motion.obj_uv.shape==(batch,16,2)
        assert motion.interacting.shape==(batch,16) and motion.interacting.dtype==torch.bool
        masks=F.avg_pool2d(motion.masks.float(),16)
        mass=masks.sum(dim=(-2,-1),keepdim=True)
        pooled=((frame0.float()[:,None] * masks[:,:,None]).sum(dim=(-2,-1)) /
                mass.flatten(2).clamp_min(1e-6))
        appearances=self.appearance(pooled)
        appearances=appearances * (mass.flatten(2)>0)
        flag=motion.interacting[...,None]
        uv=torch.where(flag,motion.obj_uv,motion.arm_uv)
        features=torch.where(flag,appearances[:,1,None],appearances[:,0,None]).float()
        v,u=torch.meshgrid(torch.arange(8,device=uv.device),torch.arange(8,device=uv.device),indexing="ij")
        centers=(uv.float()+.5)/16-.5
        heat=torch.exp(-(centers[:,:,None,None]-torch.stack((u,v),dim=-1)).square().sum(-1)/(2*.875**2))
        appearance_grid=features[:,:,:,None,None]*heat[:,:,None]
        stage_grid=torch.stack(((~motion.interacting)*1.,motion.interacting*1.),dim=-1)
        stage_grid=stage_grid[:,:,:,None,None]*heat[:,:,None]
        fields=torch.cat((appearance_grid,stage_grid),dim=2)
        # The index within each latent step is an ordered channel, not a mean.
        fields=fields.reshape(batch,4,4,-1,8,8).permute(0,2,3,1,4,5).flatten(1,2)
        encoded=self.encoder(fields)
        assert encoded.shape[2:]==(4,4,4)
        return encoded.permute(0,2,3,4,1).reshape(batch,64,-1)


def external_future_slots(frames,device):
    assert frames>=4
    f=torch.arange(frames-4,frames,device=device)
    y=torch.arange(4,device=device)
    x=torch.arange(4,device=device)
    return (f[:,None,None]*32+y[None,:,None]*8+x[None,None,:]).flatten()


@contextmanager
def inject_spatial(rt,module,frame0,motion,*,audit=True,record_norms=False):
    tower=rt.pipeline.visual_tower
    stack=rt.pipeline.policy_variant.packed_block_stack
    assert len(stack.packed_blocks)==30
    layers={stack.packed_blocks[i]: n for n,i in enumerate(module.layers)}
    encoded=module(frame0,motion)
    stats={"calls":0,"layer_calls":0,"wrist_max":0.,"untouched_max":0.,"external_residual_max":0.,"norms":[]}
    geometry={}
    prepare=dual_stream_execution.prepare_packed_video_inputs
    original_forward=stack.forward
    original_checkpoint=checkpoint.checkpoint

    def prepared(**kwargs):
        if kwargs["visual_tower"] is tower:
            z=kwargs["noisy_video_latents"]
            assert z.shape[-2:]==(8,16)
            frames=int(z.shape[2])
            assert geometry.get("frames",frames)==frames
            if "frames" not in geometry:
                geometry["frames"]=frames
                geometry["slots"]=external_future_slots(frames,z.device)
            stats["calls"]+=1
        return prepare(**kwargs)

    def update(layer,h):
        slots=geometry["slots"]
        per_sample=2*geometry["frames"]*32
        count=encoded.shape[0]
        assert h.shape[-1]==MODEL_WIDTH
        r=module.output[layers[layer]](encoded).to(h)
        if count>1 and h.shape[:2]==(1,count*per_sample):
            # The native variable-length executor concatenates equal sized,
            # attention-isolated sequences on its token axis.
            offsets=torch.arange(count,device=h.device)[:,None]*per_sample
            slots=(offsets+slots[None]).flatten()
            r=r.flatten(0,1)[None]
        else:
            assert h.shape[:2]==(count,per_sample),h.shape
        if record_norms and stats["layer_calls"]<len(layers):
            source=h.detach().index_select(1,slots).float().reshape(count,-1)
            delta=r.detach().float().reshape(count,-1).norm(dim=1)
            stats["norms"].append(torch.stack((delta,delta/source.norm(dim=1).clamp_min(1e-12)),dim=1))
        adjusted=h.index_add(1,slots,r)
        if audit and stats["layer_calls"]<len(layers):
            with torch.no_grad():
                delta=(adjusted-h).abs()
                remaining=torch.ones(h.shape[1],device=h.device,dtype=torch.bool)
                remaining[slots]=False
                small=delta.reshape(count,2*geometry["frames"],4,8,MODEL_WIDTH)
                stats["wrist_max"]=max(stats["wrist_max"],float(small[:,:,:,4:].max()))
                stats["untouched_max"]=max(stats["untouched_max"],float(delta[:,remaining].max()))
                stats["external_residual_max"]=max(stats["external_residual_max"],float(r.detach().abs().max()))
        stats["layer_calls"]+=1
        return adjusted

    def before(layer,args):
        return (update(layer,args[0]),*args[1:])

    def active_checkpoint(fn,*args,**kwargs):
        if fn in layers:
            # Apply before checkpointing so each recompute receives its own
            # already conditioned tokens even after this scope has exited.
            args=(update(fn,args[0]),*args[1:])
        return original_checkpoint(fn,*args,**kwargs)

    def forward(*args,**kwargs):
        with ExitStack() as guards:
            if kwargs.get("use_activation_checkpointing",False) and torch.is_grad_enabled():
                guards.enter_context(patch.object(checkpoint,"checkpoint",active_checkpoint))
            else:
                for layer in layers:
                    guards.callback(layer.register_forward_pre_hook(before).remove)
            return original_forward(*args,**kwargs)

    with ExitStack() as guards:
        for owner in (dual_stream_execution,batch_execution):
            guards.enter_context(patch.object(owner,"prepare_packed_video_inputs",prepared))
        guards.enter_context(patch.object(stack,"forward",forward))
        yield stats
