"""Two separately wrappable V2 modules, initialized from the robot video release."""
from dataclasses import replace
from pathlib import Path
import json
import re

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from open_wam.configs import DynamicsObjective, ReferenceAssetsDevicePolicy, load_experiment_config
from open_wam.configs.enums import DualExpertActionExpertInitMode
from open_wam.models.common.video_geometry import unpatchify_video_sequence, video_token_grid_from_latent_shape
from open_wam.models.visual_tower.grid_ids import build_video_grid_ids
from open_wam.models.visual_tower.shared_transformer_layout import select_chunk_slices
from open_wam.models.policy_variants.dual_expert.sequence_layout import build_action_grid_ids_for_sequence
from open_wam.pipelines import build_variant_pipeline_from_config

from wan_v1_network import MIXED, PRE, VIDEO_CORE, LoRALinear, attention_block
from wan_v2_action_init import initialize
from wan_v2_spatial import SpatialIntent


class Video(nn.Module):
    def __init__(self,core,blocks,text,mean,std,*,lora=True):
        super().__init__()
        self.core=core
        self.blocks=nn.ModuleList(blocks)
        self.requires_grad_(False)
        self.register_buffer('text',text,persistent=False)
        self.intent=SpatialIntent(mean,std)
        if lora:
            for block in self.blocks:
                for key in ('to_q','to_v'):
                    setattr(block.attn1,key,LoRALinear(getattr(block.attn1,key)))

    def _execute_block(self,*args):
        if torch.is_grad_enabled():
            return checkpoint(attention_block,*args,use_reentrant=False)
        return attention_block(*args)

    def forward(self,anchor,z,t,condition,*,capture=False):
        if capture and torch.is_grad_enabled():raise ValueError('KV capture requires no_grad')
        b=len(z);z=torch.cat((anchor,z),2)
        grid=video_token_grid_from_latent_shape(z,patch_size=self.core.patch_size)
        pre=self.core.prepare_exact_single_stream_inputs(dict(noisy_latents=z,text_emb=self.text.expand(b,-1,-1),
            grid_id=build_video_grid_ids(grid,device=z.device)[None].expand(b,-1,-1),
            timesteps=F.pad(t,(1,0))),action_mode=False)
        mask=torch.ones((160,160),device=z.device,dtype=torch.bool);mask[:32,32:]=False
        h=pre['hidden_states'];kv=[]
        encoded=self.intent(condition) if condition is not None else None
        for i,block in enumerate(self.blocks):
            if encoded is not None and i%2==0:
                h=self.intent.layers[i//2](h,encoded)
            args=(block,h,pre['timestep_proj'],pre['rotary_emb'],pre['text_hidden_states'],mask)
            h,k,v=self._execute_block(*args)
            if capture:kv.append((k.detach(),v.detach()))
        shift,scale=select_chunk_slices(self.core.scale_shift_table[None]+pre['temb'][:,:,None],2)
        tokens=self.core.proj_out((self.core.norm_out(h.float())*(1+scale)+shift).to(h))
        return unpatchify_video_sequence(self.core.patch_size,tokens,5,8,16,batch_size=b)[:,:,1:],tuple(kv)


class Action(nn.Module):
    def __init__(self,expert,blocks,mode,proprio):
        super().__init__()
        self.expert=expert
        self.blocks=nn.ModuleList(blocks)
        self.mode=mode
        self.proprio=proprio
        self.requires_grad_(True)

    def _execute_block(self,*args):
        if torch.is_grad_enabled():
            return checkpoint(attention_block,*args,use_reentrant=False)
        return attention_block(*args)

    def forward(self,a,t,proprio,kv):
        b=len(a)
        if len(kv)!=30 or proprio.shape!=(b,8):raise ValueError('action context')
        mode=self.mode(DynamicsObjective.VIDEO_CONDITIONED_ACTION.value,batch_size=b).to(a)[:,None]
        context=torch.cat((mode.new_zeros(b,512,mode.shape[-1]),mode),1)
        q=self.proprio(proprio.to(self.proprio.proj.weight))[:,None].expand(-1,16,-1)
        grid=build_action_grid_ids_for_sequence(batch_size=b,seq_len=16,action_tokens_per_frame=4,device=a.device,frame_shift=1)
        pre=self.expert.pre_dit(action_tokens=a,timestep=t,context=context,action_grid_ids=grid,hidden_context=q)
        h=pre.tokens
        for block,pair in zip(self.blocks,kv,strict=True):
            args=(block,h,pre.t_mod,pre.freqs[:,:,None],pre.context,None,pair)
            h,_,_=self._execute_block(*args)
        return self.expert.post_dit(h,pre)


def build(out,device,*,report=False):
    cfg=load_experiment_config(MIXED/'resolved_config.yaml') # architecture only
    cfg=replace(cfg,policy_variant=replace(cfg.policy_variant,action_expert_init_mode=DualExpertActionExpertInitMode.RANDOM),
                inference=replace(cfg.inference,guidance_scale=1.,action_guidance_scale=1.))
    assert not cfg.backbone.load_reference_core_weights
    pipe=build_variant_pipeline_from_config(cfg)
    source=torch.load(PRE/'model_state.pt',weights_only=True,mmap=True,map_location='cpu')['model_state_dict']
    dest=pipe.state_dict()
    mapping={re.sub(r'^visual_tower\.core\.blocks\.(\d+)\.',r'policy_variant.packed_block_stack.packed_blocks.\1.video_block.',k):k for k in source}
    vkeys=[k for k in dest if '.video_block.' in k or k.startswith('visual_tower.frontend.')
           or (k.startswith('visual_tower.core.') and k.split('.')[2] in VIDEO_CORE)]
    assert len(vkeys)==831 and sum(dest[k].numel() for k in vkeys)==5000417616
    with torch.no_grad():
        for k in vkeys:
            w=source[mapping[k]];assert w.shape==dest[k].shape
            dest[k].copy_(w)
    pairs=pipe.policy_variant.packed_block_stack.packed_blocks
    for i,p in enumerate(pairs):
        initialize(p.action_block,source,i)
    del source,dest
    core=pipe.visual_tower.core
    asset=pipe.visual_tower.frontend.reference_assets
    text=asset.encode_text(('',),device=device,dtype=torch.bfloat16).detach()
    asset.config=replace(asset.config,reference_assets_device_policy=ReferenceAssetsDevicePolicy.RUNTIME)
    asset.vae.to(device=device,dtype=torch.bfloat16).eval().requires_grad_(False)
    action=Action(pipe.policy_variant.action_expert,[p.action_block for p in pairs],
                  core.generalist_mode_context_encoder,core.proprio_hidden_context_encoder)
    core.generalist_mode_context_encoder=None;core.proprio_hidden_context_encoder=None
    stats=json.loads((Path(out)/'operation_stats.json').read_text())
    # Keep native RoPE buffers in their original precision. Optimize FP32 trainable weights.
    video=Video(core,[p.video_block for p in pairs],text,stats['mean'],stats['std'])
    for p in video.parameters():
        if not p.requires_grad:p.data=p.data.to(torch.bfloat16)
    video.to(device);action.to(device)
    assert not ({id(x) for x in video.parameters()}&{id(x) for x in action.parameters()})
    if report:
        (Path(out)/'video_source_mapping.json').write_text(json.dumps({k:mapping[k] for k in vkeys},indent=2))
    return cfg,pipe,video,action


@torch.no_grad()
def encode(pipe,views,device):
    batch=pipe.canonicalize(views)
    return pipe.visual_tower.frontend.reference_assets.encode_video(batch.video.to(device),
                    placements=batch.placements,reset_cache=True).detach().clone()
