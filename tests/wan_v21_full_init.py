"""Fresh V2/V2.1 initialization for full-parameter training."""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import re

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from open_wam.configs import ReferenceAssetsDevicePolicy, load_experiment_config
from open_wam.configs.enums import DualExpertActionExpertInitMode
from open_wam.pipelines import build_variant_pipeline_from_config
from wan_v1_network import LoRALinear, VIDEO_CORE, attention_block
from wan_v2_action_init import initialize
from wan_v21_model import ComposableAction, ComposableVideo
from wan_v21_heatmap import HeatmapSpatialResidual


class NativeBlock(nn.Module):
    """One FSDP unit. Recompute inside the unit while its parameters are gathered."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, *args):
        if torch.is_grad_enabled():
            return checkpoint(attention_block, self.block, *args, use_reentrant=False)
        return attention_block(self.block, *args)


class _BlockCalls:
    def _execute_block(self, block, *args):
        return block(*args)


class FullVideo(_BlockCalls, ComposableVideo):
    pass


class FullAction(_BlockCalls, ComposableAction):
    pass


def parameter_groups(video, action):
    video_groups, action_groups = defaultdict(list), defaultdict(list)
    for name, p in video.named_parameters():
        if p.requires_grad:
            group = ("video_heatmap" if name.startswith("heatmap_spatial.") else
                     "video_mode" if name.startswith("operation.") else
                     "video_spatial" if name.startswith("intent.") else "video_backbone")
            video_groups[group].append(p)
    for name, p in action.named_parameters():
        if p.requires_grad:
            group = ("action_direct" if name.startswith(("direct.", "direct_layers."))
                     else "action_expert")
            action_groups[group].append(p)
    parameters = [p for group in (*video_groups.values(), *action_groups.values()) for p in group]
    if len(parameters) != len({id(p) for p in parameters}):
        raise ValueError("duplicate optimizer parameter")
    return dict(video_groups), dict(action_groups)


def numel(parameters):
    return sum(p.numel() for p in parameters)


def build(settings, device, evidence=None):
    torch.manual_seed(settings["seed"])
    descriptor = Path(settings["architecture_descriptor"])
    cfg = load_experiment_config(descriptor)
    cfg = replace(cfg, policy_variant=replace(cfg.policy_variant,
                  action_expert_init_mode=DualExpertActionExpertInitMode.RANDOM),
                  inference=replace(cfg.inference, guidance_scale=1., action_guidance_scale=1.))
    if cfg.backbone.load_reference_core_weights:
        raise ValueError("architecture descriptor enables a second weight load")
    pipe = build_variant_pipeline_from_config(cfg)
    pipe.requires_grad_(False)
    pretrained = Path(settings["robot_pretrained"])
    source = torch.load(pretrained, weights_only=True, map_location="cpu", mmap=True)["model_state_dict"]
    dest = pipe.state_dict()
    mapping = {re.sub(r"^visual_tower\.core\.blocks\.(\d+)\.",
                      r"policy_variant.packed_block_stack.packed_blocks.\1.video_block.", name): name
               for name in source}
    video_keys = [k for k in dest if ".video_block." in k or k.startswith("visual_tower.frontend.")
                  or (k.startswith("visual_tower.core.") and k.split(".")[2] in VIDEO_CORE)]
    if len(video_keys) != 831 or sum(dest[k].numel() for k in video_keys) != 5_000_417_616:
        raise ValueError("robot video release mapping changed")
    with torch.no_grad():
        for key in video_keys:
            original = source[mapping[key]]
            if dest[key].shape != original.shape:
                raise ValueError(f"incompatible robot video tensor {key}")
            dest[key].copy_(original)
            if evidence is not None and not torch.equal(dest[key], original.to(dest[key].dtype)):
                raise ValueError(f"inexact robot video copy {key}")

    pairs = pipe.policy_variant.packed_block_stack.packed_blocks
    interpolation = [initialize(pair.action_block, source, i) for i, pair in enumerate(pairs)]
    del source, dest
    core = pipe.visual_tower.core
    original_blocks = [p.video_block for p in pairs]
    if len(core.blocks):
        if list(core.blocks) != original_blocks:
            raise ValueError("unexpected Video core block ownership")
        core.blocks = nn.ModuleList()
    action = FullAction(pipe.policy_variant.action_expert, [NativeBlock(p.action_block) for p in pairs],
                        core.generalist_mode_context_encoder, core.proprio_hidden_context_encoder)
    core.generalist_mode_context_encoder = None
    core.proprio_hidden_context_encoder = None
    asset = pipe.visual_tower.frontend.reference_assets
    if asset.vae is None or asset.text_encoder is None:
        raise ValueError("reference VAE/text encoder missing")
    for module in (asset.vae, asset.text_encoder):
        module.eval().requires_grad_(False)
    asset.config = replace(asset.config, reference_assets_device_policy=ReferenceAssetsDevicePolicy.RUNTIME)
    asset.vae.to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        blank = asset.encode_text(("",), device=device, dtype=torch.bfloat16).detach().cpu()
    stats = json.loads(Path(settings["proprio_stats"]).read_text())
    video = FullVideo(core, [NativeBlock(b) for b in original_blocks], blank,
                      stats["mean"], stats["std"], lora=False)
    video.blocks.requires_grad_(True)
    for name, p in core.named_parameters():
        if name.split(".")[0] in (*VIDEO_CORE, "norm_out"):
            p.requires_grad_(True)
    composable = settings["variant"] == "v21"
    video.add_adapters(composable)
    action.add_adapters(composable, subtask=composable)
    heatmap_settings = settings.get("video_heatmap_spatial")
    if heatmap_settings is not None:
        if not composable:
            raise ValueError("V2.1+ requires the full V2.1 model")
        # Shared modules are already initialized; the Heatmap owns a separate CPU RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(heatmap_settings["init_seed"])
            video.heatmap_spatial = HeatmapSpatialResidual(heatmap_settings["sigma_px"])
    vg, ag = parameter_groups(video, action)
    counts = {k: numel(v) for k,v in (vg | ag).items()}
    required = dict(video_backbone=4_999_787_712, video_spatial=30_360_832,
                    action_expert=2_563_085_319)
    if composable:
        required.update(video_mode=5_944_832, action_direct=9_039_232)
    if heatmap_settings is not None:
        required["video_heatmap"] = 5_950_592
    if counts != required:
        raise ValueError(f"unexpected active counts {counts} vs {required}")
    if any(isinstance(module, LoRALinear) for root in (video, action) for module in root.modules()):
        raise ValueError("LoRA present in full-parameter mode")

    if evidence is not None:
        active = {id(p) for group in (vg | ag).values() for p in group}
        frozen = {name:p.numel() for name,p in pipe.named_parameters() if id(p) not in active}
        report = dict(robot_pretrained=str(pretrained), pretrained_manifest_sha256=settings["robot_pretrained_sha256"],
                      shape_descriptor=str(descriptor), video_loaded_keys=len(video_keys),
                      all_loaded_tensors_equal=True, video_state_map={k:mapping[k] for k in video_keys},
                      action_block_interpolation=interpolation, trainable=counts,
                      excluded_native_container_parameters=frozen, excluded_native_total=sum(frozen.values()),
                      frozen=dict(vae=numel(asset.vae.parameters()), text_encoder=numel(asset.text_encoder.parameters())),
                      blank_text_shape=list(blank.shape), lora_count=0, seed=settings["seed"])
        evidence.write_text(json.dumps(report, indent=2)+"\n")
    return cfg, pipe, video, action, vg, ag


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(json.loads(args.config.read_text()), torch.device("cpu"), evidence=args.output)
