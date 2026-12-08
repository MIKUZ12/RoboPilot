"""Composable intent adapters and a strict, read-only Exp A checkpoint loader."""
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn import functional as F

from open_wam.configs import DynamicsObjective, ReferenceAssetsDevicePolicy, load_experiment_config
from open_wam.configs.enums import DualExpertActionExpertInitMode
from open_wam.models.common.video_geometry import unpatchify_video_sequence, video_token_grid_from_latent_shape
from open_wam.models.policy_variants.dual_expert.sequence_layout import build_action_grid_ids_for_sequence
from open_wam.models.visual_tower.grid_ids import build_video_grid_ids
from open_wam.models.visual_tower.shared_transformer_layout import select_chunk_slices
from open_wam.pipelines import build_variant_pipeline_from_config
from wan_v1_network import MIXED, PRE, VIDEO_CORE
from wan_v2_network import Action, Video
from wan_v21_heatmap import HeatmapInputs, pack_heatmaps, rasterize
from wan_v2_spatial import Intent, mlp, sample_video, zero_proj

MODES = ('MOVE_OPEN', 'GRASP', 'MOVE_CLOSED', 'RELEASE')
CLOSE = (False, True, True, False)
PARENT = Path('/ML-vePFS/novel_rd/jesse/experiments/v2-event-ab-10k-AjwjfPHI/Exp_A')


@dataclass
class ComposableIntent(Intent):
    operation_mode: torch.Tensor
    mode_valid: torch.Tensor

    def validate(self):
        self._validate_shared()
        if self.path.shape != (len(self.state),32,6):
            raise ValueError('invalid PATH shape')

    def _validate_shared(self):
        b = len(self.state)
        fields = ((self.mask, (b, 1, 128, 128)),
                  (self.state, (b, 8)), (self.grip, (b, 2)), (self.keypoints, (b, 2, 2)),
                  (self.valid, (b, 2)), (self.operation_mode, (b,)), (self.mode_valid, (b,)))
        if any(x.shape != shape for x, shape in fields):
            raise ValueError('invalid composable intent tensor shape')
        if self.operation_mode.dtype != torch.long or self.mode_valid.dtype != torch.bool:
            raise ValueError('invalid Mode or compatibility dtype')
        mode = self.operation_mode
        if not torch.all((mode >= 0) & (mode < len(MODES))):
            raise ValueError('invalid operation Mode')
        expected = F.one_hot(torch.as_tensor(CLOSE, device=mode.device)[mode].long(), 2)
        binary = self.grip.eq(0) | self.grip.eq(1)
        if not torch.all(binary) or not torch.all(self.grip.sum(1) == 1):
            raise ValueError('Terminal GRIP must be one-hot')
        if not torch.all((~self.mode_valid[:, None]) | self.grip.eq(expected)):
            raise ValueError('Terminal GRIP conflicts with operation Mode')


@dataclass
class RoutedIntent(ComposableIntent):
    """The path and text tensors contain only the rows selected for each route."""
    is_subtask: torch.Tensor
    subtask_tokens: torch.Tensor
    subtask_mask: torch.Tensor

    def route_rows(self):
        return (~self.is_subtask).nonzero().flatten(), self.is_subtask.nonzero().flatten()

    def validate(self):
        self._validate_shared()
        if self.is_subtask.shape != (len(self.state),) or self.is_subtask.dtype != torch.bool:
            raise ValueError('expected one explicit route per operation')
        path_rows, text_rows = self.route_rows()
        if self.path.shape != (len(path_rows),32,6):
            raise ValueError('only PATH rows may supply coordinates')
        if (self.subtask_tokens.ndim != 3 or self.subtask_tokens.shape[0] != len(text_rows)
                or self.subtask_tokens.shape[-1] != 4096 or self.subtask_tokens.requires_grad
                or self.subtask_mask.shape != self.subtask_tokens.shape[:2] or self.subtask_mask.dtype != torch.bool
                or not torch.all(self.subtask_mask.any(dim=1))):
            raise ValueError('expected frozen native text for SUBTASK rows only')


@torch.no_grad()
def encode_subtasks(asset, prompts, device):
    if not prompts or any(not isinstance(x,str) or not x.strip() for x in prompts):
        raise ValueError('SUBTASK requires a non-empty local instruction')
    tokenized = asset.tokenizer(list(prompts), padding='max_length', max_length=asset.config.max_text_tokens,
                                truncation=True, add_special_tokens=True, return_attention_mask=True, return_tensors='pt')
    mask = tokenized.attention_mask.bool().to(device)
    text = asset.encode_text(tuple(prompts),device=device,dtype=torch.bfloat16)
    if text is None or text.shape[:2] != mask.shape or not mask.any(dim=1).all():
        raise ValueError('native Wan text encoding is unavailable')
    length = int(mask.sum(dim=1).max())
    return text[:,:length].detach(),mask[:,:length]


def routed_spatial(intent,c):
    path_rows,_ = c.route_rows()
    points = torch.where(c.valid[...,None].bool(),c.keypoints/127,0.)
    geo = intent.geometry(torch.cat((points.flatten(1),c.valid.float()),1))+intent.type_emb.weight[1]
    path = intent.coord(c.path)+intent.type_emb.weight[0]
    scatter = path.new_zeros(len(c.state),32,128).index_copy(0,path_rows,path)
    tokens = torch.cat((scatter,geo[:,None]),dim=1)
    key_mask = torch.cat((~c.is_subtask[:,None].expand(-1,32),torch.ones_like(c.is_subtask[:,None])),dim=1)
    mask = F.avg_pool2d(c.mask.float(),16)
    obj = intent.obj(mask).permute(0,2,3,1)*(mask.sum((1,2,3))>0)[:,None,None,None]
    return (tokens,obj,intent.grip(c.grip),intent.state((c.state-intent.mean)/intent.std)),key_mask[:,None,None]


def routed_video_context(blank,c):
    _,text_rows = c.route_rows()
    length = c.subtask_tokens.shape[1]
    text = blank.new_zeros(len(c.state),length,blank.shape[-1]).index_copy(0,text_rows,c.subtask_tokens.to(blank))
    valid = c.is_subtask.new_zeros(len(c.state),length).index_copy(0,text_rows,c.subtask_mask)
    context = torch.cat((blank.expand(len(c.state),-1,-1),text),dim=1)
    keep_blank = torch.ones((len(c.state),160),device=blank.device,dtype=torch.bool)
    keep_blank[:,32:] = ~c.is_subtask[:,None]
    mask = torch.cat((keep_blank[:,:,None].expand(-1,-1,blank.shape[1]),(~keep_blank)[:,:,None]&valid[:,None]),dim=2)
    return context,mask[:,None]


class VideoMode(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(4, 128)
        self.projections = nn.ModuleList(zero_proj() for _ in range(15))

    def inject(self, h, feat, valid, layer):
        delta = self.projections[layer](feat).to(h)[:, None]
        future = torch.where(valid[:, None, None], h[:, 32:] + delta, h[:, 32:])
        return torch.cat((h[:, :32], future), 1)


class IntentTokens(nn.Module):
    def __init__(self,subtask=False):
        super().__init__()
        self.path = mlp(6)
        self.geometry = mlp(6)
        self.grip = mlp(2)
        self.mode = nn.Embedding(4, 128)
        self.types = nn.Embedding(4, 128)
        if subtask:
            self.text_proj = nn.Sequential(nn.LayerNorm(4096),nn.Linear(4096,128))
            self.text_type = nn.Parameter(torch.zeros(128))

    def forward(self, c):
        points = torch.where(c.valid[..., None].bool(), c.keypoints / 127, 0)
        geometry = self.geometry(torch.cat((points.flatten(1), c.valid.float()), 1))
        return torch.cat((self.path(c.path) + self.types.weight[0],
                          (geometry + self.types.weight[1])[:, None],
                          (self.grip(c.grip) + self.types.weight[2])[:, None],
                          (self.mode(c.operation_mode) + self.types.weight[3])[:, None]), 1)

    def routed(self,c):
        if not hasattr(self,'text_proj'):
            raise ValueError('this Action Expert was initialized without the SUBTASK adapter')
        path_rows,text_rows = c.route_rows()
        b = len(c.state)
        points = torch.where(c.valid[...,None].bool(),c.keypoints/127,0.)
        geo = self.geometry(torch.cat((points.flatten(1),c.valid.float()),1))+self.types.weight[1]
        shared = torch.stack((geo,self.grip(c.grip)+self.types.weight[2],self.mode(c.operation_mode)+self.types.weight[3]),1)
        path = self.path(c.path)+self.types.weight[0]
        text = self.text_proj(c.subtask_tokens)+self.text_type
        path = path.new_zeros(b,32,128).index_copy(0,path_rows,path)
        text = text.new_zeros(b,text.shape[1],128).index_copy(0,text_rows,text)
        text_valid = c.is_subtask.new_zeros(b,text.shape[1]).index_copy(0,text_rows,c.subtask_mask)
        flags = torch.cat((~c.is_subtask[:,None].expand(-1,32),torch.ones_like(c.is_subtask[:,None]).expand(-1,2),
                           c.mode_valid[:,None],text_valid),1)
        return torch.cat((path,shared,text),1),flags[:,None,None],c.mode_valid|c.is_subtask


class IntentAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(2048)
        self.q = nn.Linear(2048, 128)
        self.k = nn.Linear(128, 128)
        self.v = nn.Linear(128, 128)
        self.out = nn.Linear(128, 2048)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h, intent, valid, key_mask=None):
        def heads(x):
            return x.reshape(len(x), -1, 4, 32).transpose(1, 2)
        context = F.scaled_dot_product_attention(heads(self.q(self.norm(h))),
                                                 heads(self.k(intent)), heads(self.v(intent)),attn_mask=key_mask)
        delta = self.out(context.transpose(1, 2).reshape(len(h), 16, 128)).to(h)
        return torch.where(valid[:, None, None], h + delta, h)


def prepare_heatmap(condition, sigma_px):
    if isinstance(condition, RoutedIntent):
        path_rows, _ = condition.route_rows()
    else:
        path_rows = torch.arange(len(condition.state), device=condition.state.device)
    if len(condition.path) != len(path_rows):
        raise ValueError("only explicit PATH rows can populate Heatmap")
    if not len(path_rows):
        return HeatmapInputs(path_rows, condition.path.new_empty((0,16,48)))
    return HeatmapInputs(path_rows, pack_heatmaps(rasterize(condition.path, sigma_px)))


class ComposableVideo(Video):
    def add_adapters(self, enabled=True):
        self.heatmap_spatial = None
        self.operation = VideoMode().to(self.intent.mean.device) if enabled else None

    def forward(self, anchor, z, t, condition, *, capture=False, heatmap=None):
        if self.operation is None or condition is None:
            return super().forward(anchor, z, t, condition, capture=capture)
        if capture and torch.is_grad_enabled():
            raise ValueError('KV capture requires no_grad')
        b = len(z)
        routed = isinstance(condition,RoutedIntent) and len(condition.subtask_tokens)>0
        text,text_mask = routed_video_context(self.text,condition) if routed else (self.text.expand(b,-1,-1),None)
        z = torch.cat((anchor, z), 2)
        grid = video_token_grid_from_latent_shape(z, patch_size=self.core.patch_size)
        pre = self.core.prepare_exact_single_stream_inputs(
            dict(noisy_latents=z, text_emb=text,
                 grid_id=build_video_grid_ids(grid, device=z.device)[None].expand(b, -1, -1),
                 timesteps=F.pad(t, (1, 0))), action_mode=False)
        mask = torch.ones((160, 160), device=z.device, dtype=torch.bool)
        mask[:32, 32:] = False
        h, kv = pre['hidden_states'], []
        encoded,key_mask = routed_spatial(self.intent,condition) if routed else (self.intent(condition),None)
        mode = self.operation.embedding(condition.operation_mode)
        heat_features = None
        if self.heatmap_spatial is not None:
            if heatmap is None:
                heatmap = prepare_heatmap(condition, self.heatmap_spatial.sigma_px)
            if (len(heatmap.path_rows) != len(condition.path)
                    or (routed and bool(condition.is_subtask[heatmap.path_rows].any()))):
                raise ValueError("Heatmap rows must belong to the explicit PATH route")
            if len(heatmap.path_rows):
                heat_features = self.heatmap_spatial.encoder(heatmap.patches)
        for i, block in enumerate(self.blocks):
            if i % 2 == 0:
                h = self.intent.layers[i // 2](h, encoded,key_mask)
                h = self.operation.inject(h, mode, condition.mode_valid, i // 2)
                if heat_features is not None:
                    h = self.heatmap_spatial.inject(h, heat_features, heatmap.path_rows, i // 2)
            args = (block, h, pre['timestep_proj'], pre['rotary_emb'], pre['text_hidden_states'], mask,None,text_mask)
            h,k,v=self._execute_block(*args)
            if capture:
                kv.append((k.detach(),v.detach()))
        shift, scale = select_chunk_slices(self.core.scale_shift_table[None] + pre['temb'][:, :, None], 2)
        tokens = self.core.proj_out((self.core.norm_out(h.float()) * (1 + scale) + shift).to(h))
        return unpatchify_video_sequence(self.core.patch_size, tokens, 5, 8, 16, batch_size=b)[:, :, 1:], tuple(kv)


class ComposableAction(Action):
    def add_adapters(self, enabled=True, subtask=False):
        device = next(self.parameters()).device
        self.direct = IntentTokens(subtask=subtask).to(device) if enabled else None
        self.direct_layers = nn.ModuleList(IntentAttention() for _ in range(15)).to(device) if enabled else None

    def forward(self, a, t, proprio, kv, condition=None):
        if self.direct is None or condition is None:
            return super().forward(a, t, proprio, kv)
        b = len(a)
        if len(kv) != 30 or proprio.shape != (b, 8):
            raise ValueError('action context')
        mode = self.mode(DynamicsObjective.VIDEO_CONDITIONED_ACTION.value, batch_size=b).to(a)[:, None]
        context = torch.cat((mode.new_zeros(b, 512, mode.shape[-1]), mode), 1)
        q = self.proprio(proprio.to(self.proprio.proj.weight))[:, None].expand(-1, 16, -1)
        grid = build_action_grid_ids_for_sequence(batch_size=b, seq_len=16, action_tokens_per_frame=4,
                                                  device=a.device, frame_shift=1)
        pre = self.expert.pre_dit(action_tokens=a, timestep=t, context=context, action_grid_ids=grid, hidden_context=q)
        h = pre.tokens
        routed = isinstance(condition,RoutedIntent) and len(condition.subtask_tokens)>0
        direct,key_mask,valid = self.direct.routed(condition) if routed else (self.direct(condition),None,condition.mode_valid)
        for i, (block, pair) in enumerate(zip(self.blocks, kv, strict=True)):
            if i % 2 == 0:
                h = self.direct_layers[i // 2](h, direct, valid,key_mask)
            args = (block, h, pre.t_mod, pre.freqs[:, :, None], pre.context, None, pair)
            h,_,_=self._execute_block(*args)
        return self.expert.post_dit(h, pre)


def restore_backbone(parent, device):
    cfg = load_experiment_config(MIXED / 'resolved_config.yaml')
    cfg = replace(cfg, policy_variant=replace(cfg.policy_variant,
                  action_expert_init_mode=DualExpertActionExpertInitMode.RANDOM),
                  inference=replace(cfg.inference, guidance_scale=1., action_guidance_scale=1.))
    assert not cfg.backbone.load_reference_core_weights
    pipe = build_variant_pipeline_from_config(cfg)
    src = torch.load(PRE / 'model_state.pt', weights_only=True, mmap=True, map_location='cpu')['model_state_dict']
    dest = pipe.state_dict()
    mapping = {re.sub(r'^visual_tower\.core\.blocks\.(\d+)\.',
                      r'policy_variant.packed_block_stack.packed_blocks.\1.video_block.', k): k for k in src}
    keys = [k for k in dest if '.video_block.' in k or k.startswith('visual_tower.frontend.')
            or (k.startswith('visual_tower.core.') and k.split('.')[2] in VIDEO_CORE)]
    assert len(keys) == 831 and sum(dest[k].numel() for k in keys) == 5000417616
    with torch.no_grad():
        for key in keys:
            value = src[mapping[key]]
            assert value.shape == dest[key].shape
            dest[key].copy_(value)
    del src, dest
    core = pipe.visual_tower.core
    asset = pipe.visual_tower.frontend.reference_assets
    text = asset.encode_text(('',), device=device, dtype=torch.bfloat16).detach()
    asset.config = replace(asset.config, reference_assets_device_policy=ReferenceAssetsDevicePolicy.RUNTIME)
    asset.vae.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    pairs = pipe.policy_variant.packed_block_stack.packed_blocks
    action = ComposableAction(pipe.policy_variant.action_expert, [p.action_block for p in pairs],
                              core.generalist_mode_context_encoder, core.proprio_hidden_context_encoder)
    core.generalist_mode_context_encoder = None
    core.proprio_hidden_context_encoder = None
    stats = json.loads((parent / 'operation_stats.json').read_text())
    video = ComposableVideo(core, [p.video_block for p in pairs], text, stats['mean'], stats['std'])
    for p in video.parameters():
        if not p.requires_grad:
            p.data = p.data.to(torch.bfloat16)
    return cfg, pipe, video.to(device), action.to(device)


def checkpoint_load(device, *, video_mode=True, direct_intent=True, subtask=False, parent=PARENT):
    """Load the old architecture and checkpoint strictly before attaching new parameters."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
    from torch.distributed.checkpoint import FileSystemReader

    cfg, pipe, video, action = restore_backbone(parent, device)
    saved = parent / 'training' / 'step_10000'
    packed = torch.load(saved / 'video.pt', mmap=True, weights_only=True, map_location='cpu')
    trainable = {k: p for k, p in video.named_parameters() if p.requires_grad}
    if packed['step'] != 10000 or trainable.keys() != packed['video'].keys():
        raise ValueError('Exp A video adapter keys or step mismatch')
    with torch.no_grad():
        for key, dest in trainable.items():
            source = packed['video'][key]
            if dest.shape != source.shape or dest.dtype != source.dtype:
                raise ValueError(f'incompatible video adapter {key}')
            dest.copy_(source)
    action_state = action.state_dict()
    reader = FileSystemReader(saved / 'action')
    metadata = {k.removeprefix('action.'): v for k, v in reader.read_metadata().state_dict_metadata.items()
                if k.startswith('action.')}
    if action_state.keys() != metadata.keys():
        raise ValueError('Exp A action key mismatch')
    for key, dest in action_state.items():
        source = metadata[key]
        if dest.shape != source.size or dest.dtype != source.properties.dtype:
            raise ValueError(f'incompatible action parameter {key}')
    dcp.load({'action': action_state}, storage_reader=reader, planner=DefaultLoadPlanner(allow_partial_load=False))
    action.load_state_dict(action_state, strict=True)
    prior = (set(video.state_dict()), set(action.state_dict()))
    video.add_adapters(video_mode)
    action.add_adapters(direct_intent,subtask=subtask)
    for module, keys, allowed in ((video, prior[0], ('operation.',)), (action, prior[1], ('direct.', 'direct_layers.'))):
        now = set(module.state_dict())
        if not keys <= now or any(not k.startswith(allowed) for k in now - keys):
            raise ValueError('unexpected V2.1 parameter change')
    return cfg, pipe, video.eval(), action.eval()


def trainable_groups(video, action):
    groups = dict(original_video_adapter=[], original_video_lora=[], video_mode=[],
                  original_action=[], action_intent=[])
    for name, p in video.named_parameters():
        if p.requires_grad:
            group = 'video_mode' if name.startswith('operation.') else (
                'original_video_adapter' if name.startswith('intent.') else 'original_video_lora')
            groups[group].append(p)
    for name, p in action.named_parameters():
        if p.requires_grad:
            group = 'action_intent' if name.startswith(('direct.', 'direct_layers.')) else 'original_action'
            groups[group].append(p)
    params = [p for group in groups.values() for p in group]
    if len(params) != len({id(p) for p in params}):
        raise ValueError('cross-module parameter ownership')
    return groups


def swap_future_kv(base, donor=None):
    """Diagnostics only. Keep the source anchor and mask futures by removing their keys."""
    if len(base) != 30 or (donor is not None and len(donor) != 30):
        raise ValueError('expected 30 layers')
    for cache in (base,) if donor is None else (base, donor):
        for pair in cache:
            if any(x.requires_grad or x.ndim != 4 or x.shape[2] != 160 for x in pair):
                raise ValueError('expected detached cold-start native K/V')
    if donor is None:
        return tuple(tuple(x[:, :, :32] for x in pair) for pair in base)
    return tuple(tuple(torch.cat((x[:, :, :32], y[:, :, 32:]), 2)
                       for x, y in zip(a, b, strict=True)) for a, b in zip(base, donor, strict=True))


def generate_prefix(video, anchor, noise, video_intent, **video_inputs):
    return sample_video(lambda z, t, capture: video(anchor, z, t, video_intent, capture=capture, **video_inputs),
                        noise, prefix_only=True)[1]


def mechanism_action(action, action_noisy, timestep, condition, cache, *,
                     action_intent=None, replace_kv=None, future_only=False, anchor_only=False):
    if len(cache) != 30 or sum((future_only, anchor_only)) > 1:
        raise ValueError('invalid diagnostic cache selection')
    if future_only and replace_kv is None or anchor_only and replace_kv is not None:
        raise ValueError('invalid diagnostic cache donor')
    if anchor_only or future_only:
        cache = swap_future_kv(cache, replace_kv)
    elif replace_kv is not None:
        cache = replace_kv
    direct = condition if action_intent is None else action_intent
    return action(action_noisy, timestep, condition.state, cache, direct)
