"""Check backend routing, residual support, and linearity on real deploy activations."""
import logging
import time
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf

from steer_s1.deploy.optimizations.dit_cache import DiTVelocityCache
from steer_s1.model.architectures.dual_system.future_kv_injector import FutureKVMotionInjector

from .inference import RUN, clean_tensor, configure, read_case, SEED, LATENT_SEED, write_json


def delta(a, b):
    return {"actions_max_abs": float(np.abs(a["actions"]-b["actions"]).max()),
            "latent_max_abs": float((a["latents"]-b["latents"]).abs().max())}


def main():
    logging.basicConfig(level=logging.INFO)
    server = configure("Steer-S1-RoboDojo", "cuda:0")
    server._init_policy()
    engine = server.engine
    arch = engine.architecture
    payload, _ = read_case("drawer")
    clean = clean_tensor(payload["images"]["head_camera"])
    torch.manual_seed(LATENT_SEED)
    module = FutureKVMotionInjector(width=3072, layers=(4, 14, 24), scale=.25).to(arch.device)
    z = torch.randn(1, 32, generator=torch.Generator().manual_seed(LATENT_SEED)).to(arch.device)
    arch.install_future_kv_injector(module)
    out = RUN / "results/deployment"
    out.mkdir(exist_ok=True)
    capture = {}
    original_decode = arch._decode_generation_outputs
    generated_latents = None

    def capture_latents(latents, **kwargs):
        nonlocal generated_latents
        generated_latents = latents.detach().float().cpu()
        return original_decode(latents, **kwargs)

    arch._decode_generation_outputs = capture_latents

    def differences(mod, args, kwargs, output):
        layer, key, value = args
        if layer not in module.layers or layer in capture:
            return
        prefix = kwargs["first_future"]
        k, v = output
        capture[layer] = {
            "prefix_indices": [0, prefix], "future_indices": [prefix, key.shape[1]],
            "prefix_key_match": torch.equal(key[:,:prefix], k[:,:prefix]),
            "prefix_value_match": torch.equal(value[:,:prefix], v[:,:prefix]),
            "future_key_changed": int(torch.count_nonzero(key[:,prefix:] != k[:,prefix:])),
            "future_value_changed": int(torch.count_nonzero(value[:,prefix:] != v[:,prefix:])),
            "clean_rgb_shape": list(kwargs["clean_rgb"].shape),
        }
        if layer != module.layers[0]:
            return
        zero = torch.zeros_like(key, dtype=torch.float32)
        f = {**kwargs}
        def residual(c, rgb):
            return mod(layer, zero, zero, **{**f, "latent": c, "clean_rgb": rgb})
        residual1 = residual(z, f["clean_rgb"])
        residual2 = residual(-.3*z, f["clean_rgb"])
        residual3 = residual(.7*z, f["clean_rgb"])
        different_rgb = residual(z, torch.zeros_like(f["clean_rgb"]))
        capture[layer]["linearity_max_abs"] = float(max((u+v-w).abs().max()
                                                     for u,v,w in zip(residual1,residual2,residual3)))
        capture[layer]["clean_rgb_sensitivity_rms"] = [float((u-v).square().mean().sqrt())
                                                       for u,v in zip(residual1,different_rgb)]

    def infer(latent=None):
        server.reset()
        obs = server._obs_preprocessor.preprocess(dict(payload))
        conditions = server._policy._build_conditions(obs)
        conditions["seed"] = SEED
        if latent is not None:
            conditions.update(motion_latent=latent, motion_clean_rgb=clean)
        torch.cuda.synchronize()
        now = time.monotonic()
        result = engine.generate(conditions)
        result["latents"] = generated_latents
        torch.cuda.synchronize()
        return result, time.monotonic()-now

    original, _ = infer()
    hook = module.register_forward_hook(differences, with_kwargs=True)
    active, _ = infer(z)
    hook.remove()
    counts = {"graphs": 0, "compiled_loop_calls": 0}
    backend = torch._dynamo.lookup_backend("eager")

    def count_compile(gm, example_inputs):
        counts["graphs"] += 1
        return backend(gm, example_inputs)

    real_compile = torch.compile
    with patch("torch.compile", side_effect=lambda fn, **opts: real_compile(fn, backend=count_compile, **opts)):
        arch.apply_compile_optimizations(OmegaConf.create({
            "enabled": True,
            "self_attn": {"enabled": True, "torch_mode": "default"},
        }))
    actual_compiled = arch._compiled_mot_run_joint_loop
    if actual_compiled is None:
        raise RuntimeError("compile setup did not install a loop")

    def count_calls(*args, **kwargs):
        counts["compiled_loop_calls"] += 1
        return actual_compiled(*args, **kwargs)

    arch._compiled_mot_run_joint_loop = count_calls
    compiled, compile_seconds = infer()
    engine._dit_cache = DiTVelocityCache(cosine_threshold=.99, max_consecutive_skips=3)
    before = counts.copy()
    protected, active_seconds = infer(z)
    active_stats = engine._dit_cache.stats.copy()
    protected_other, _ = infer(-z)
    result = {
        "compile_backend": "torch.compile using eager graph backend",
        "compile_bypass_delta": delta(compiled, original),
        "compile_first_seconds": compile_seconds,
        "counts_before_motion_requests": before, "counts_after_motion_requests": counts,
        "compile_loop_still_installed": arch._compiled_mot_run_joint_loop is not None,
        "active_vs_unoptimized": delta(protected, active),
        "z_vs_minus_z": delta(protected, protected_other),
        "active_cache_stats": active_stats, "active_seconds": active_seconds,
        "prefix_and_linearity": capture,
    }
    write_json(out / "summary.json", result)
    server.shutdown()


if __name__ == "__main__":
    main()
