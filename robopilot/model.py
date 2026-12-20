"""RoboPilot joint MoT with Spatial Execution Plan (SEP). The upstream installation and foundation stay untouched."""
import torch
from torch import nn
from torch.nn.utils import parametrize

from openwam.model.architectures.dual_system.mot_driver import DualSystemMoTDriver
from openwam.deploy.denoise_schedule import schedule_sync

from .motion import MotionEncoder, MotionInjector
from .spatial import Layout, STATIC, RGB, WORLD, PACKED, masked_flow_loss, unfold


class WorldChannels(nn.Module):
    """Give RGB and SEP independent optimizer state, keeping one fused operation."""

    def __init__(self, output):
        super().__init__()
        self.output = output

    def right_inverse(self, fused):
        # Wan flattens (patch position, channel) for output weights and bias.
        x = fused.unflatten(0, (4, WORLD)) if self.output else fused
        return tuple(t.clone(memory_format=torch.contiguous_format)
                     for t in x.split((RGB, PACKED), dim=1))

    def forward(self, rgb, sep):
        combined = torch.cat((rgb, sep), dim=1)
        return combined.flatten(0, 1) if self.output else combined


def sep_parameters(dit):
    if not parametrize.is_parametrized(dit.patch_embedding, "weight"):
        return ()
    inp, out = dit.patch_embedding.parametrizations, dit.head.head.parametrizations
    return (inp.weight.original1, out.weight.original1, out.bias.original1)


@torch.no_grad()
def expand_world(dit, split_sep_projections=False):
    """Migrate the loaded Wan projection rows in (patch_position, channel) order."""
    conv, head = dit.patch_embedding, dit.head.head
    if conv.in_channels != RGB or conv.kernel_size != (1, 2, 2) or head.out_features != 4*RGB:
        raise ValueError("Expected a native 48-channel TI2V DiT, patch (1,2,2)")
    kwargs = dict(device=conv.weight.device, dtype=conv.weight.dtype)
    inp = nn.Conv3d(WORLD, conv.out_channels, conv.kernel_size, stride=conv.stride, **kwargs)
    inp.weight.zero_()
    inp.weight[:, :RGB].copy_(conv.weight)
    inp.bias.copy_(conv.bias)
    out = nn.Linear(head.in_features, 4*WORLD, **kwargs)
    for new, old in ((out.weight, head.weight), (out.bias, head.bias)):
        new.zero_()
        new.unflatten(0, (4, WORLD))[:, :RGB].copy_(old.unflatten(0, (4, RGB)))
    if split_sep_projections:
        parametrize.register_parametrization(inp, "weight", WorldChannels(False))
        parametrize.register_parametrization(out, "weight", WorldChannels(True))
        parametrize.register_parametrization(out, "bias", WorldChannels(True))
    dit.patch_embedding = inp
    dit.in_dim = WORLD
    dit.head.head = out


class MotionDriver(DualSystemMoTDriver):
    """Per-forward state. Inject outside the native checkpointed attention body."""
    def __init__(self, native, injector, features):
        super().__init__(native.video_backbone, native.action_backbone, **native._mot_driver_kwargs)
        self.injector = injector
        self.features = features

    def step(self, layer_id, vstate, astate, **kwargs):
        vstate.hidden_states = self.injector(layer_id, self.features, vstate.hidden_states)
        return super().step(layer_id, vstate, astate, **kwargs)


def draw(scheduler, like):
    ids = torch.randint(len(scheduler.timesteps), (len(like),))
    t = scheduler.timesteps[ids].to(like)
    sigma = scheduler.sigmas[ids].to(like).view(-1, *([1] * (like.ndim - 1)))
    return ids, t, sigma


class RoboPilot(nn.Module):
    """Wrap an owned, loaded OpenWAM instance. Modes correspond to ablations A/B/C."""
    def __init__(self, native, mode="joint", width=256, heads=8, lambda_gpm=None,
                 lambda_video=1.0, lambda_action=1.0, *, lambda_sep=None, split_sep_projections=False):
        super().__init__()
        if mode not in ("native", "motion", "joint"):
            raise ValueError(mode)
        self.native = native
        self.mode = mode
        if lambda_gpm is not None and lambda_sep is not None and lambda_gpm != lambda_sep:
            raise ValueError("Conflicting SEP weights in legacy and new configuration")
        if lambda_sep is None:
            lambda_sep = 1.0 if lambda_gpm is None else lambda_gpm
        self.lambda_sep = self.lambda_gpm = lambda_sep
        self.lambda_video = lambda_video
        self.lambda_action = lambda_action
        vb = native.video_backbone
        if mode != "native":
            self.encoder = MotionEncoder(width, heads).to(native.device, native.dtype)
            self.injector = MotionInjector(vb.num_layers, width, vb.dim).to(native.device, native.dtype)
        if mode == "joint":
            expand_world(vb.dit, split_sep_projections)
        self.train(native.training)

    def train(self, mode=True):
        super().train(mode)
        self.native.video_backbone.vae.eval()
        self.native.video_backbone.text_encoder.eval()
        return self

    def condition(self, batch):
        if self.mode == "native":
            return None, None
        x = {key: batch[key].to(self.native.device) for key in STATIC}
        layout = Layout.from_present(x["entity_present"])
        return self.encoder(x, layout), layout

    def predict(self, world, action, tv, ta, context, features):
        """Joint velocity. Only the current observation and noisy states enter MoT."""
        n = self.native
        vb, ab = n.video_backbone, n.action_backbone
        ckpt = self.training and context.get("use_gradient_checkpointing", False)
        params = {k: context[k] for k in ("context", "context_mask", "seq_lens") if k in context}
        params.update(latents=world, timestep=tv, first_frame_latents=world[:, :, :1],
                      fuse_vae_embedding_in_latents=True, force_per_token_t_mod=True,
                      zero_clean_prefix_t_mod=True, use_gradient_checkpointing=ckpt,
                      _proprio_sample_mask=context.get("proprio_mask"))
        if self.mode == "native":
            return n(action, ta, proprio=context["proprio"], **params)
        params = n._append_proprio_context_token(params, context["proprio"])
        vstate = vb.prepare(**params)
        astate = ab.prepare_state(action, ta, context=params["context"],
                                  context_mask=params["context_mask"], use_gradient_checkpointing=ckpt)
        driver = MotionDriver(n, self.injector, features)
        vstate, astate = driver.run_joint_loop(vstate, astate, use_gradient_checkpointing=ckpt)
        return vb.finalize(vstate), ab.extract_prediction(astate)

    def prepare(self, samples):
        """Keep native list-of-samples preprocessing; pad only the spatial fields."""
        from entity_dataset import collate
        # The upstream transform adds vace_video in place. Keep Loader rows reusable.
        if 'vae_latent' in samples[0]:
            from .vae_cache import CachedPreprocessor
            inputs = CachedPreprocessor(self.native).prepare(samples)
        else:
            inputs = self.native.prepare_inputs([dict(s) for s in samples])
        if inputs["input_latents"].shape[1:] != (RGB, 3, 24, 20) or "first_frame_latents" not in inputs:
            raise ValueError("Expected TI2V clean prefix and three latent positions")
        if self.mode == "native":
            return inputs, {}
        # Existing sidecars and the variable-length collator use the legacy field names.
        rows = []
        for sample in samples:
            row = {k: sample[k] for k in STATIC}
            if self.mode == "joint":
                for suffix in ("target", "valid"):
                    key, legacy = "future_sep_" + suffix, "future_gpm_" + suffix
                    row[legacy] = sample[key] if key in sample else sample[legacy]
            rows.append(row)
        batch = collate(rows)
        return inputs, batch

    def forward(self, samples):
        return self.compute_loss(*self.prepare(samples))

    def compute_loss(self, inputs, batch):
        n = self.native
        z, a = inputs["input_latents"], inputs["actions"]
        vi, tv, sv = draw(n.video_scheduler, z)
        nz = torch.randn_like(z)
        rgb = (1-sv)*z + sv*nz
        rgb[:, :, :1] = inputs["first_frame_latents"]
        ai, ta, sa = draw(n.action_scheduler, a)
        na = torch.randn_like(a)
        noisy_a = n.action_scheduler.add_noise(a, na, sa)
        features, layout = self.condition(batch)
        world = rgb
        if self.mode == "joint":
            g = layout.pack(batch["future_gpm_target"].to(z.device)).to(z.dtype)
            valid = layout.pack(batch["future_gpm_valid"].to(z.device))
            ng = torch.randn_like(g)
            # Only static structure clamps the input. Visibility is loss-only.
            noisy_g = ((1-sv)*g + sv*ng).masked_fill(~layout.support, 0)
            world = torch.cat([rgb, with_zero_prefix(noisy_g)], 1)

        v, u = self.predict(world, noisy_a, tv, ta, inputs, features)
        video = n._compute_video_loss(v[:, :RGB], nz-z, vi, inputs, z.device)
        target = n.action_scheduler.training_target(a, na)
        action = n._compute_action_loss(u, target, ai, n.action_scheduler, inputs, z.device)
        sep = masked_flow_loss(v[:, RGB:, 1:], ng-g, valid) if self.mode == "joint" else video.new_zeros(())
        loss = self.lambda_video*video + self.lambda_action*action + self.lambda_sep*sep
        return dict(loss=loss, loss_video=video.detach(), loss_action=action.detach(),
                    loss_sep=sep.detach(), loss_gpm=sep.detach())

    @torch.no_grad()
    def generate(self, observation, *, steps=20, seed=42, decode=False):
        """One current observation. Only normalized RoboDojo action slots are returned."""
        if steps < 1:
            raise ValueError("Expected at least one denoising step")
        was_training = self.training
        self.eval()
        try:
            return self._generate(observation, steps, seed, decode)
        finally:
            # The native inference preprocessor and schedule_sync reset both schedulers.
            self.native.init_training_schedulers()
            self.train(was_training)

    def _generate(self, obs, steps, seed, decode):
        n = self.native
        vb, ab = n.video_backbone, n.action_backbone
        ref = obs["first_frame_image"]
        if isinstance(ref, list) and len(ref) != 1:
            raise ValueError("Inference accepts exactly one current RGB canvas")
        inputs = vb.preprocess_input_for_inference(
            prompt=obs["prompt"], first_frame_image=ref, num_frames=9, height=384, width=320,
            seed=seed, num_inference_steps=steps, shift=vb.shift_video, tiled=False)
        z, clean = inputs["latents"], inputs["first_frame_latents"]
        inputs["proprio"] = obs["proprio"].to(z)
        if "proprio_mask" in obs:
            inputs["proprio_mask"] = obs["proprio_mask"].unsqueeze(0).to(z.device)
        features, layout = self.condition({k: obs[k][None] for k in STATIC} if self.mode != "native" else {})
        rng = torch.Generator(device=z.device).manual_seed(seed)
        noise = torch.randn((1, 32, 80), device=z.device, dtype=z.dtype, generator=rng)
        a = noise.clone()
        active = torch.zeros(80, device=z.device, dtype=torch.bool)
        active[:10] = active[34:44] = True
        z[:, :, :1] = clean
        world = z
        if self.mode == "joint":
            g = torch.randn((1, PACKED, 2, 24, 20), device=z.device, dtype=z.dtype, generator=rng)
            world = torch.cat([z, with_zero_prefix(g.masked_fill(~layout.support, 0))], 1)
        vs, ac = n.video_scheduler, n.action_scheduler
        schedule = schedule_sync(vs, ac, num_steps=steps, shift=ab.shift_action, shift_video=vb.shift_video)
        for (tv, ta), (tv2, ta2) in zip(schedule, schedule[1:]):
            v, u = self.predict(world, a, z.new_tensor([tv]), z.new_tensor([ta]), inputs, features)
            world = world + v * ((tv2-tv)/vs.num_train_timesteps)
            world[:, :RGB, :1] = clean
            if self.mode == "joint":
                world[:, RGB:, :1] = 0
                world[:, RGB:, 1:].masked_fill_(~layout.support, 0)
            sa, sa2 = ta/ac.num_train_timesteps, ta2/ac.num_train_timesteps
            a = torch.where(active, ac.flow_step(u, sa, sa2, a), noise*sa2)
        rgb = world[:, :RGB]
        sep = unfold(world[:, RGB:, 1:]) if self.mode == "joint" else None
        return dict(action=a.float(), rgb_latents=rgb, future_sep=sep, future_gpm=sep,
                    video=vb.decode_video(rgb, tiled=False) if decode else None)


def with_zero_prefix(x):
    return torch.cat([torch.zeros_like(x[:, :, :1]), x], dim=2)
