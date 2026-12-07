"""Single-backbone WAM. Each cold window owns its own first-step video K/V."""
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from open_wam.configs import DynamicsObjective, ReferenceAssetsDevicePolicy, load_experiment_config
from open_wam.models.common.video_geometry import unpatchify_video_sequence, video_token_grid_from_latent_shape
from open_wam.models.common.flow_inference import build_video_flow_match_inference_scheduler, build_action_flow_match_inference_scheduler
from open_wam.models.policy_variants.dual_expert.packed_block import _prepare_self_attention_inputs_native, _apply_post_attention_native
from open_wam.models.policy_variants.dual_expert.sequence_layout import build_action_grid_ids_for_sequence
from open_wam.models.visual_tower.grid_ids import build_video_grid_ids
from open_wam.models.visual_tower.shared_transformer_layout import select_chunk_slices
from open_wam.pipelines import build_variant_pipeline_from_config
from open_wam.runtime.checkpoints import notify_checkpoint_loaded

ROOT = Path(__file__).resolve().parents[2]
MIXED = ROOT / "ckpt/OpenWAM-IDM-Mixed-CF64k"
PRE = ROOT / "ckpt/OpenWAM-Pretraining"
VIDEO_CORE = ("patch_embedding_mlp", "scale_shift_table", "proj_out", "text_proj", "time_conditioner")


def load_sources(pipe, out):
    sources = [torch.load(path/"model_state.pt", mmap=True, weights_only=True, map_location="cpu")["model_state_dict"]
               for path in (PRE, MIXED)]
    pre, mixed = sources
    mapping = {re.sub(r"^visual_tower\.core\.blocks\.(\d+)\.", r"policy_variant.packed_block_stack.packed_blocks.\1.video_block.", k): k for k in pre}
    dest = pipe.state_dict()
    assert dest.keys() == mixed.keys()
    video = {k for k in dest if ".video_block." in k or k.startswith("visual_tower.frontend.")
             or (k.startswith("visual_tower.core.") and k.split(".")[2] in VIDEO_CORE)}
    assert len(video) == 831 and sum(dest[k].numel() for k in video) == 5000417616
    state = {k: pre[mapping[k]] if k in video else mixed[k] for k in dest}
    assert all(x.shape == dest[k].shape for k,x in state.items())
    pipe.load_state_dict(state, strict=True)
    notify_checkpoint_loaded(pipe,loaded_state_keys=frozenset(state),missing_state_keys=frozenset())
    assert all(torch.equal(t, state[k].to(t)) for k,t in pipe.state_dict().items())
    report = {k: {"source":PRE.name if k in video else MIXED.name, "key":mapping[k] if k in video else k,
                  "shape":list(t.shape),"numel":t.numel()} for k,t in dest.items()}
    (out/"weight_map.json").write_text(json.dumps(report))


class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features,16,bias=False,device=base.weight.device)
        self.up = nn.Linear(16,base.out_features,bias=False,device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.base(x) + self.up(self.down(x)).to(x.dtype)


@dataclass
class Condition:
    arm_mask: torch.Tensor
    object_mask: torch.Tensor
    uv: torch.Tensor
    grip: torch.Tensor


class SpatialInputs(nn.Module):
    def __init__(self):
        super().__init__()
        self.appearance = nn.Linear(48,24)
        self.motion = nn.Sequential(nn.Conv3d(100,64,(1,3,3),stride=(1,2,2),padding=(0,1,1)),nn.SiLU(),
                                    nn.Conv3d(64,64,3,padding=1),nn.SiLU())
        self.object = nn.Sequential(nn.Conv2d(1,64,3,stride=2,padding=1),nn.SiLU())
        self.grip = nn.Sequential(nn.Linear(8,64),nn.SiLU(),nn.Linear(64,64))
        self.outputs = nn.ModuleDict({k:nn.ModuleList(nn.Linear(64,3072) for _ in range(15))
                                      for k in ("motion","object","grip")})
        for p in self.outputs.parameters():
            nn.init.zeros_(p)

    def forward(self,anchor,c):
        b = len(anchor)
        arm = F.avg_pool2d(c.arm_mask.float(),16)
        obj = F.avg_pool2d(c.object_mask.float(),16)
        count = arm.sum((2,3))
        pooled = (anchor[:,:,0,:,:8].float()*arm).sum((2,3))/count.clamp_min(1e-6)
        appearance = self.appearance(pooled) * (count>0)
        bins = torch.arange(8,device=anchor.device)
        yy,xx = torch.meshgrid(bins,bins,indexing="ij")
        grid = torch.stack((xx,yy),-1)
        mean = (c.uv.float()+.5)/16-.5
        heat = torch.exp(-((grid-mean[:,:,None,None]).square().sum(-1))/(2*.875**2))
        planes = torch.cat((appearance,appearance.new_ones(b,1)),dim=-1)
        rendered = heat[:,:,None] * planes[:,None,:,None,None]
        motion = self.motion(rendered.reshape(b,4,100,8,8).transpose(1,2)).permute(0,2,3,4,1)
        obj_features = self.object(obj).permute(0,2,3,1)[:,None].expand(-1,4,-1,-1,-1)
        obj_features = obj_features * (obj.sum((1,2,3))>0)[:,None,None,None,None]
        grip = self.grip(c.grip.float().reshape(b,4,8))[:,:,None,None,:].expand(-1,-1,4,4,-1)
        return motion,obj_features,grip

    def residual(self,features,layer):
        m,o,g = (self.outputs[k][layer//2](x) for k,x in zip(("motion","object","grip"),features,strict=True))
        future = torch.cat((m+o,g),dim=3).reshape(m.size(0),128,3072)
        return F.pad(future,(0,0,32,0))


def attention_block(block,hidden,temb,rope,text,mask=None,visual_kv=None,text_mask=None):
    a = _prepare_self_attention_inputs_native(block,hidden,temb=temb,rotary_emb=rope)
    key,value = a["key"],a["value"]
    if visual_kv is not None:
        vk,vv = visual_kv
        assert not vk.requires_grad and not vv.requires_grad
        key = torch.cat((vk,key),dim=2)
        value = torch.cat((vv,value),dim=2)
    attended = F.scaled_dot_product_attention(a["query"],key,value,attn_mask=mask,dropout_p=0.)
    mixed = block.attn1.to_out[1](block.attn1.to_out[0](attended.transpose(1,2).flatten(2,3)))
    h = _apply_post_attention_native(block,hidden,mixed_attn_output=mixed,encoder_hidden_states=text,
                 cross_attention_mask=text_mask,
                 **{k:a[k] for k in ("gate_msa","c_shift_msa","c_scale_msa","c_gate_msa")})
    return h,a["key"],a["value"]


class WAM(nn.Module):
    def __init__(self,device,out):
        super().__init__()
        cfg = load_experiment_config(MIXED/"resolved_config.yaml")
        self.config = replace(cfg,inference=replace(cfg.inference,guidance_scale=1.,action_guidance_scale=1.))
        self.pipe = build_variant_pipeline_from_config(self.config)
        load_sources(self.pipe,out)
        self.pipe.eval().requires_grad_(False)
        self.pipe.to(device=device)  # Preserve native RoPE buffer precision and FP32 initialization.
        asset = self.pipe.visual_tower.frontend.reference_assets
        self.register_buffer("empty_text",asset.encode_text(("",),device=device,dtype=torch.bfloat16).detach(),persistent=False)
        asset.config=replace(asset.config,reference_assets_device_policy=ReferenceAssetsDevicePolicy.RUNTIME)
        asset.vae.to(device=device,dtype=torch.bfloat16).eval().requires_grad_(False)
        self.inject = SpatialInputs().to(device)
        for layer in self.blocks:
            for block,paths in ((layer.video_block,("attn1.to_q","attn1.to_v")),
                                (layer.action_block,tuple(f"{attn}.{proj}" for attn in ("attn1","attn2")
                                     for proj in ("to_q","to_k","to_v","to_out.0"))+("ffn.net.0.proj","ffn.net.2"))):
                for path in paths:
                    parent,leaf=path.rsplit(".",1)
                    module=block.get_submodule(parent)
                    setattr(module,leaf,LoRALinear(getattr(module,leaf)))
        for module in (self.expert.action_embedder,self.expert.action_proj_out,self.expert.hidden_context_proj,
                       self.pipe.visual_tower.core.proprio_hidden_context_encoder):
            module.float().requires_grad_(True)
        assert len(self.blocks)==30

    @property
    def blocks(self):
        return self.pipe.policy_variant.packed_block_stack.packed_blocks

    @property
    def expert(self):
        return self.pipe.policy_variant.action_expert

    def groups(self):
        groups={k:[] for k in ("injectors","video_lora","action")}
        for name,p in self.named_parameters():
            if p.requires_grad:
                key="injectors" if name.startswith("inject.") else "video_lora" if ".video_block." in name else "action"
                groups[key].append(p)
        return groups

    @torch.no_grad()
    def encode(self,views):
        p=self.pipe.canonicalize(views)
        return self.pipe.visual_tower.frontend.reference_assets.encode_video(p.video.to(self.empty_text.device),
                              placements=p.placements,reset_cache=True).detach().clone()

    def video(self,anchor,future,times,c,*,capture=False):
        assert anchor.shape[1:]==(48,1,8,16) and future.shape[1:]==(48,4,8,16)
        assert not capture or not torch.is_grad_enabled()
        b=len(anchor)
        tower=self.pipe.visual_tower
        core=tower.core
        z=torch.cat((anchor,future),dim=2)
        grid=video_token_grid_from_latent_shape(z,patch_size=core.patch_size)
        pre=core.prepare_exact_single_stream_inputs(dict(noisy_latents=z,text_emb=self.empty_text.expand(b,-1,-1),
            grid_id=build_video_grid_ids(grid,device=z.device)[None].expand(b,-1,-1),
            timesteps=F.pad(times,(1,0))),action_mode=False)
        h=pre["hidden_states"]
        mask=torch.ones((160,160),device=z.device,dtype=torch.bool)
        mask[:32,32:]=False
        features=self.inject(anchor,c) if c is not None else None
        kv=[]
        for i,pair in enumerate(self.blocks):
            if features is not None and i%2==0:
                h=h+self.inject.residual(features,i).to(h)
            args=(pair.video_block,h,pre["timestep_proj"],pre["rotary_emb"],pre["text_hidden_states"],mask)
            if torch.is_grad_enabled():
                h,_,_=checkpoint(attention_block,*args,use_reentrant=False)
            else:
                h,k,v=attention_block(*args)
                if capture:
                    kv.append((k.detach(),v.detach()))
        shift,scale=select_chunk_slices(core.scale_shift_table[None]+pre["temb"][:,:,None],2)
        tokens=core.proj_out((core.norm_out(h.float())*(1+scale)+shift).to(h))
        flow=unpatchify_video_sequence(core.patch_size,tokens,5,8,16,batch_size=b)[:,:,1:]
        return flow,tuple(kv)

    def action(self,a,times,q,kv):
        assert len(kv)==30 and q.shape==(len(a),8)
        tower=self.pipe.visual_tower
        cond=self.pipe.policy_variant.conditioning
        ctx,count=cond.append_generalist_mode_text_token(tower,torch.zeros_like(self.empty_text).expand(len(a),-1,-1),
                                                  DynamicsObjective.VIDEO_CONDITIONED_ACTION)
        assert count==1
        hidden=cond.action_hidden_context_for_tokens(tower,q,action_tokens=a,action_tokens_per_frame=4)
        grid=build_action_grid_ids_for_sequence(batch_size=len(a),seq_len=16,action_tokens_per_frame=4,
                                                device=a.device,frame_shift=1)
        pre=self.expert.pre_dit(action_tokens=a,timestep=times,context=ctx,action_grid_ids=grid,hidden_context=hidden)
        h=pre.tokens
        for p,v in zip(self.blocks,kv,strict=True):
            args=(p.action_block,h,pre.t_mod,pre.freqs[:,:,None],pre.context,None,v)
            if torch.is_grad_enabled():
                h,_,_=checkpoint(attention_block,*args,use_reentrant=False)
            else:
                h,_,_=attention_block(*args)
        return self.expert.post_dit(h,pre)

    def schedulers(self):
        kwargs=dict(training_config=self.config.training,inference_config=self.config.inference)
        return build_video_flow_match_inference_scheduler(**kwargs),build_action_flow_match_inference_scheduler(**kwargs)

    @torch.no_grad()
    def sample(self,anchor,video_noise,action_noise,c,q):
        vs,acs=self.schedulers()
        assert vs.sigmas[0]==1 and len(vs.timesteps)==len(acs.timesteps)==20
        z,a=video_noise,action_noise
        for i,t in enumerate(vs.timesteps):
            flow,cache=self.video(anchor,z,t.to(z.device).expand(len(z),4),c,capture=i==0)
            if i==0:
                first=cache
            z=vs.step(flow,t,z)
        for t in acs.timesteps:
            flow=self.action(a,t.to(a.device).expand(len(a),16),q,first)
            a=acs.step(flow,t,a)
        return z,a,first
