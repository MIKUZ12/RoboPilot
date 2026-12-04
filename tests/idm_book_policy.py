"""Frozen OpenWAM consumer and future-wrist attention intervention for the book experiment."""

from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import torch
from open_wam.evals.libero_policy_runtime import (
    CURRENT_FRONTEND_ENCODE_MODE, LiberoPolicyLoadOptions, LiberoPolicyRuntimeRole, load_libero_policy_runtime,
)
from open_wam.models.policy_variants import PolicyInferContext, PolicyOutputModality
from open_wam.models.policy_variants.contracts import PolicyGeneratedVideo, PolicyTemporalGeometry
from open_wam.models.policy_variants.dual_expert import inference as dual
from open_wam.models.policy_variants.dual_expert.attention_packed import mask_local_future_wrist_keys
from open_wam.models.training_provenance import PolicyTrainingProvenance
from open_wam.pipelines.video_action_composition import resolve_policy_video_action_consumer_plan

from idm_book_data import ROOT, SEED, VIEWS


class FrozenIDM:
    def __init__(self):
        ckpt = ROOT / "ckpt/OpenWAM-IDM-Mixed-CF64k"
        self.rt = load_libero_policy_runtime(LiberoPolicyLoadOptions(
            config=ckpt / "resolved_config.yaml", checkpoint=ckpt / "model_state.pt",
            set_overrides=("backbone.load_text_conditioning=false",), merge_checkpoint_runtime_config=False,
            source="book paired diagnostic", checkpoint_error="Mixed IDM checkpoint required",
            raw_window_frames=None, startup_model_obs_frames=1, startup_env_init_steps=1,
            inference_window_size=None, rollout_frame_chunk_size=4, action_only_rollout=False,
            policy_action_route="generated_video_then_action", execute_action_steps=16, execute_frame_chunk_size=None,
            frontend_encode_mode=CURRENT_FRONTEND_ENCODE_MODE, reset_policy_state_each_chunk=False,
            runtime_device="cuda:0", action_device="cuda:0", frontend_device="cuda:0", decode_device="cuda:0",
            allow_deprecated_libero_config=False, allow_deprecated_frontend_encode_mode=False,
            runtime_role=LiberoPolicyRuntimeRole.VIDEO_CONDITIONED_ACTION_CONSUMER,
            provided_conditioning_modalities=(PolicyOutputModality.VIDEO,),
        ))
        cfg = self.rt.config
        self.plan = resolve_policy_video_action_consumer_plan(self.rt.pipeline.policy_variant,
                    training=PolicyTrainingProvenance.from_routes(cfg.data.dynamics_routing.active_routes))
        self.assets = self.rt.pipeline.visual_tower.frontend.reference_assets
        assert not cfg.backbone.load_text_conditioning and not self.assets.has_text_encoder
        self.device = self.rt.runtime_device
        self.config = cfg
        self.columns = cfg.data.canonical_width // (cfg.backbone.latent_stride * cfg.backbone.patch_size_w)
        self.rows = cfg.data.canonical_height // (cfg.backbone.latent_stride * cfg.backbone.patch_size_h)
        assert (self.rows, self.columns) == (4, 8)
        self.mask_calls = 0
        self.make_profile = dual.build_dual_expert_packed_coupling_attention_profile

    def masked_profile(self, **kwargs):
        profile = self.make_profile(**kwargs)
        nv, nt = kwargs["num_video_frames"], kwargs["video_tokens_per_frame"]
        future = kwargs["chunk_size_frames"]
        assert nv > future and nt == self.rows * self.columns and profile.self_attention_block_mask is None
        assert nv == 1 + future
        self.mask_calls += 1
        return mask_local_future_wrist_keys(profile, frames=nv, tokens_per_frame=nt, columns=self.columns)

    @torch.inference_mode()
    def encode(self, current, future):
        views = {}
        for name, key in zip(self.config.data.camera_names, VIEWS):
            # Both inputs are raw renderer rows. Apply OpenWAM's single vertical flip.
            images = np.concatenate([current[key][None], future[key]], axis=0)
            views[name] = torch.from_numpy(np.ascontiguousarray(images[:, ::-1]))
        packed = self.rt.pipeline.canonicalize(views)
        video = packed.video.to(self.device)
        return self.assets.encode_video(video, placements=packed.placements, reset_cache=True).detach()

    @torch.inference_mode()
    def infer(self, latents, proprio, arm, chunk=0):
        assert latents.shape[2] == 5 and np.shape(proprio) == (8,)
        pipeline = self.rt.pipeline
        dtype = pipeline.visual_tower.core.patch_embedding_mlp.weight.dtype
        observed = pipeline.prepare_visual_outputs_from_latents(latents[:, :, :1].to(dtype), task_text=None)
        future = PolicyGeneratedVideo(latents[:, :, 1:], frame_start=1,
                                      latent_space_identity=observed.frontend.latent_space_identity)
        context = PolicyInferContext(state=torch.as_tensor(proprio, device=self.device)[None, None],
                                     task_text=None,
                                     temporal_geometry=PolicyTemporalGeometry(
                                         frame_chunk_size=4, attention_window_size=self.config.inference.attention_window_size))
        scope = (patch.object(dual, "build_dual_expert_packed_coupling_attention_profile", self.masked_profile)
                 if arm == "B2" else nullcontext())
        # Every call is a fresh strict-local window; no earlier observation, language or action is supplied.
        with scope:
            step = self.plan.infer(self.rt.runner, session=self.rt.runner.reset(), context=context,
                                   visual_outputs=observed, generated_video=future, producer_device=self.device,
                                   rollout_seed=SEED, step_index=chunk)
        result = step.action_plan.actions.detach().cpu().numpy()
        if result.shape != (16, 7) or not np.isfinite(result).all():
            raise RuntimeError(f"Invalid IDM output {result.shape}")
        return result
