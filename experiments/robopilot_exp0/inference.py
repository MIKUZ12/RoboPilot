"""Run paired, fixed-noise Future KV interventions through the real deploy engine."""

import argparse
from functools import wraps
from hashlib import sha256
import json
import logging
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch import nn

from benchmarks.robodojo.prompt_template import format_prompt_for_inference
from steer_s1.deploy.optimizations.dit_cache import DiTVelocityCache
from steer_s1.deploy.server import _load_deploy_yaml, build_server_from_config
from steer_s1.model.architectures.dual_system.future_kv_injector import FutureKVMotionInjector

RUN = Path(__file__).resolve().parents[3]
PROJECT = RUN.parents[1]
REPLAY_ROOT = PROJECT / "experiments/steer-s1-robodojo-terra-csKRn3tc"
CKPT_ROOT = PROJECT / "ckpt/steers1"
SEED = 42
LATENT_SEED = 701
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
PAYLOAD_CAMERAS = ("head_camera", "left_wrist_camera", "right_wrist_camera")


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def tensor_digest(value):
    return sha256(value.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()


def read_case(name):
    jobs = {
        "drawer": REPLAY_ROOT / "cabinet_intent/cabinet_intent_layout02/gpt/organize_table",
        "sort": REPLAY_ROOT / "results/csKRn3tc_eef_native_classify_objects_by_language/gpt/classify_objects_by_language",
    }
    snapshot = RUN / "inputs" / "replay" / name
    local_records = sorted(snapshot.glob("decision_0000_*.json"))
    records = local_records or sorted(jobs[name].glob("attempt_*/episode_0000/decision_0000_*.json"))
    for record_file in records:
        episode = record_file.parent
        chunk = json.loads((episode / "chunk_0000_wam.json").read_text())
        record = json.loads(record_file.read_text())
        summary = json.loads((episode / "episode_summary.json").read_text())
        if not chunk.get("observed_tcp_poses") or record["mode"] != "guide":
            continue
        images = {}
        for camera, role in zip(CAMERAS, PAYLOAD_CAMERAS, strict=True):
            path = next(episode.glob(f"*_workspace/observations/decision_0000/{camera}.jpg"))
            with Image.open(path) as image:
                images[role] = image.convert("RGB")
        tcp = chunk["observed_tcp_poses"]["samples"][0]
        grip = chunk["observed_gripper_states"]["samples"][0]
        state = [*tcp[0], grip[0], *tcp[1], grip[1]]
        return {
            "images": images, "state": state,
            "prompt": format_prompt_for_inference(summary["instruction"]),
            "visual_prompt": {"camera": "head_camera", "coordinate_frame": record["coordinate_frame"],
                              "target_bboxes": record["target_bboxes"],
                              "coarse_trajectories": record["coarse_trajectories"]},
            "observation_step": 0, "return_chunk": True,
        }, str(episode)
    raise RuntimeError(f"Unable to resolve a guided RoboDojo observation for {name}")


def configure(name, device):
    cfg = _load_deploy_yaml()
    cfg.inference.inference_mode = "sync"
    cfg.inference.denoise_mode = "sync"
    cfg.inference.denoise_steps = 10
    cfg.optimization.compile.enabled = False
    cfg.optimization.dit_cache.enabled = False
    cfg.optimization.decode_video = False
    if name == "Steer-S1-Pretrain":
        from omegaconf import OmegaConf

        cfg.dataloader = OmegaConf.create({
            "multiview": True,
            "camera_layout": ["cam_head", "cam_left_wrist", "cam_right_wrist"],
            "target_camera": "cam_head",
            "visual_prompt": {"enabled": True, "append_guidance_text": True},
        })
        cfg.inference.num_frames = 33
        cfg.inference.video_num_frames = 9
        cfg.inference.height = 384
        cfg.inference.width = 320
    return build_server_from_config(cfg, str(CKPT_ROOT / name), device=device)


class Intervention(nn.Module):
    def __init__(self, layers, steps, branch, strength, count=10):
        super().__init__()
        self.layers, self.steps = set(layers), set(steps)
        self.branch, self.strength = branch, strength
        self.tick = -1
        self.count = count
        self.events = []

    def modify(self, name, original, first, layer):
        part = original[:, first:]
        generator = torch.Generator(device=part.device).manual_seed(10559 + layer * 9 + int(name == "V"))
        noise = torch.randn(part.shape, device=part.device, dtype=torch.float32, generator=generator)
        scale = part.float().square().mean().sqrt()
        noise = noise * (self.strength * scale / noise.square().mean().sqrt())
        changed = part + noise.to(part.dtype)
        actual = (changed.float() - part.float()).square().mean().sqrt() / scale
        return torch.cat((original[:, :first], changed), dim=1), float(actual)

    def forward(self, layer, key, value, *, first_future, latent, timestep, clean_rgb, grid):
        if layer not in self.layers or self.tick not in self.steps:
            return key, value
        event = {"layer": layer, "step": self.tick, "first_future": first_future,
                 "video_kv_shape": list(key.shape), "timestep": float(timestep[0])}
        if "K" in self.branch:
            key, event["K_rms_ratio"] = self.modify("K", key, first_future, layer)
        if "V" in self.branch:
            value, event["V_rms_ratio"] = self.modify("V", value, first_future, layer)
        self.events.append(event)
        return key, value


class InferenceProbe:
    def __init__(self, server):
        self.server, self.engine = server, server.engine
        self.arch = self.engine.architecture
        self.original_forward = self.arch.forward
        self.original_generate = self.arch.generate
        self.original_decode = self.arch._decode_generation_outputs
        self.original_prepare = self.arch.video_backbone.prepare
        self.driver = self.arch.mot_driver
        self.original_attention = self.driver._mixed_attention
        self.result = None

        @wraps(self.original_forward)
        def forward(noisy_actions, action_timestep, **kwargs):
            self.tick += 1
            injector = self.arch.future_kv_injector
            if isinstance(injector, Intervention):
                injector.tick = self.tick
            if self.tick == 0:
                self.trace.update({
                    "latent_shape": list(kwargs["latents"].shape),
                    "initial_video_sha256": tensor_digest(kwargs["latents"]),
                    "initial_action_sha256": tensor_digest(noisy_actions),
                    "action_latent_shape": list(noisy_actions.shape),
                    "clean_latent_shape": list(kwargs["first_frame_latents"].shape),
                    "context_shape_before_proprio": list(kwargs["context"].shape),
                })
            self.trace["called_video_timesteps"].append(float(kwargs["timestep"][0]))
            self.trace["called_action_timesteps"].append(float(action_timestep[0]))
            return self.original_forward(noisy_actions, action_timestep, **kwargs)

        @wraps(self.original_generate)
        def generate(*args, **kwargs):
            self.trace["schedule"] = [list(map(float, ts)) for ts in kwargs["schedule"]]
            self.result = self.original_generate(*args, **kwargs)
            return self.result

        def prepare(*args, **kwargs):
            state = self.original_prepare(*args, **kwargs)
            if self.tick == 0:
                self.trace.update({"grid": [state.grid_frames, state.grid_height, state.grid_width],
                                   "video_hidden_shape": list(state.hidden_states.shape),
                                   "time_mod_shape": list(state.time_mod.shape)})
            return state

        def attention(q, k, v, mask):
            if "qkv_shape" not in self.trace:
                frames, h, w = self.trace["grid"]
                sv, first_frame = frames * h * w, h * w
                clean = self.trace["clean_latent_shape"][2] * first_frame
                slices = [slice(0, first_frame), slice(first_frame, clean), slice(clean, sv), slice(sv, None)]
                self.trace.update({
                    "qkv_shape": [list(x.shape) for x in (q, k, v)], "mask_shape": list(mask.shape),
                    "slices": [[s.start,s.stop] for s in slices], "head_count": self.driver.num_heads,
                    "mask_visible_fractions": [[float(mask[qseg, kseg].float().mean()) if mask[qseg,kseg].numel() else None
                                                for kseg in slices] for qseg in slices],
                })
            return self.original_attention(q, k, v, mask)

        def capture_latents(latents, **kwargs):
            output = self.original_decode(latents, **kwargs)
            output["latents"] = latents.detach().cpu()
            return output

        self.arch.forward = forward
        self.arch.generate = generate
        self.arch._decode_generation_outputs = capture_latents
        self.arch.video_backbone.prepare = prepare
        self.driver._mixed_attention = attention

    def run(self, payload, latent=None, clean=None, *, native=False, compile_sentinel=False):
        self.server.reset()
        self.tick = -1
        self.trace = {"called_video_timesteps": [], "called_action_timesteps": []}
        if compile_sentinel:
            def must_not_call(*args):
                raise AssertionError("compiled path ran with an active injection request")
            self.arch._compiled_mot_run_joint_loop = must_not_call
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        t0 = time.monotonic()
        if native:
            served = self.server.predict(dict(payload))
            result = self.result
            self.trace["served_action_max_abs"] = float(
                np.max(np.abs(np.asarray(served["actions"]) - self.server._policy._project_binary_dims(result["actions"]))))
        else:
            obs = self.server._obs_preprocessor.preprocess(dict(payload))
            conditions = self.server._policy._build_conditions(obs)
            conditions["seed"] = SEED
            if latent is not None:
                conditions.update(motion_latent=latent, motion_clean_rgb=clean)
            result = self.engine.generate(conditions)
        torch.cuda.synchronize()
        self.trace.update({
            "seconds": time.monotonic() - t0, "peak_bytes": torch.cuda.max_memory_allocated(),
            "incremental_peak_bytes": torch.cuda.max_memory_allocated() - before,
            "cache_stats": self.engine._dit_cache.stats if self.engine._dit_cache is not None else None,
            "compile_requested_active_request_bypassed": compile_sentinel,
        })
        self.arch._compiled_mot_run_joint_loop = None
        self.result = None
        return result, self.trace


def clean_tensor(image):
    return torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).permute(2,0,1)[None] / 255.0


def store(out, name, result, trace, baseline=None):
    actions = np.asarray(result["actions"])
    latent = result["latents"].float().numpy()
    np.savez_compressed(out / f"{name}.npz", actions=actions, latents=latent)
    if baseline is not None:
        delta = actions - baseline["actions"]
        future0 = trace["clean_latent_shape"][2]
        ld = latent - baseline["latents"].float().numpy()
        metrics = {
            "action_rms": float(np.sqrt(np.mean(delta**2))),
            "action_max_abs": float(np.max(np.abs(delta))),
            "latent_future_rms": float(np.sqrt(np.mean(ld[:,:,future0:]**2))),
            "latent_prefix_max_abs": float(np.max(np.abs(ld[:,:,:future0]))),
        }
        if actions.shape[-1] == 20:
            metrics.update({
                "tcp_rms_cm": float(100 * np.sqrt(np.mean(np.sum(delta[:, [0,1,2,10,11,12]].reshape(-1,2,3)**2, axis=-1)))),
                "tcp_peak_cm": float(100 * np.linalg.norm(delta[:, [0,1,2,10,11,12]].reshape(-1,2,3), axis=-1).max()),
                "tcp_final_cm": (100*np.linalg.norm(delta[-1, [0,1,2,10,11,12]].reshape(2,3), axis=-1)).tolist(),
                "gripper_mae": float(np.abs(delta[:, [9,19]]).mean()),
                "gripper_binary_flips": int(np.count_nonzero((actions[:,[9,19]]>=.5) != (baseline["actions"][:,[9,19]]>=.5))),
            })
        trace["delta"] = metrics
    write_json(out / f"{name}.json", trace)


def export_predictions(arch, out, names, clean_frames):
    import imageio.v2 as iio
    for name in names:
        latent = torch.from_numpy(np.load(out / f"{name}.npz")["latents"]).to(device=arch.device,dtype=arch.dtype)
        with torch.no_grad():
            frames = arch.video_backbone.decode_video(latent, tiled=False)
        if clean_frames == 3:
            frames = frames[8:]
        iio.mimwrite(str(out / f"{name}.mp4"), [np.asarray(image.convert("RGB")) for image in frames],
                     fps=6, macro_block_size=1, quality=8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("drawer","sort"), required=True)
    parser.add_argument("--ckpt", default="Steer-S1-RoboDojo", choices=("Steer-S1-RoboDojo","Steer-S1-Pretrain"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    out = RUN / "results" / f"{args.ckpt}-{args.case}"
    out.mkdir(parents=True, exist_ok=True)
    payload, source = read_case(args.case)
    clean = clean_tensor(payload["images"]["head_camera"])
    payload["images"]["head_camera"].save(out / "clean_head.jpg")
    write_json(out / "input.json", {"source": source, "prompt": payload["prompt"],
                                   "state": payload["state"], "visual_prompt": payload["visual_prompt"],
                                   "seed": SEED, "clean_sha256": tensor_digest(clean)})
    server = configure(args.ckpt, args.device)
    if args.ckpt == "Steer-S1-Pretrain":
        from omegaconf import OmegaConf
        from steer_s1.deploy.model_loader import _build_normalizer

        dojo = CKPT_ROOT / "Steer-S1-RoboDojo"
        normalizer = _build_normalizer(OmegaConf.load(dojo / "config.yaml"), str(dojo))
        payload["state"] = normalizer.normalize(np.asarray(payload["state"], dtype=np.float32)).tolist()
        metadata = json.loads((out / "input.json").read_text())
        metadata["adaptation"] = "RoboDojo normalization, 20D to 80D state map and multiview preprocessing; raw 80D Pretrain outputs"
        metadata["normalized_state"] = payload["state"]
        write_json(out / "input.json", metadata)
    server._init_policy()
    exp = InferenceProbe(server)
    torch.manual_seed(LATENT_SEED)
    width = exp.driver.head_dim * exp.driver.num_heads
    layers = (4, 14, 24)
    motion = FutureKVMotionInjector(width=width, layers=layers, scale=0.25).to(exp.arch.device)
    z = torch.randn(1, 32, generator=torch.Generator().manual_seed(LATENT_SEED)).to(exp.arch.device)
    baseline, trace = exp.run(payload, native=True)
    store(out,"baseline",baseline,trace)
    prefix = trace["clean_latent_shape"][2]
    variants = [("repeat", None, None), ("bypass", motion, None),
                ("zero", motion, z*0), ("sfmi", motion, z)]
    steps = range(10)
    if args.ckpt == "Steer-S1-RoboDojo":
        interventions = [
            ("kv_030", layers, steps, "KV", .30),
            ("k_030", layers, steps, "K", .30), ("v_030", layers, steps, "V", .30),
        ]
        if not args.quick:
            interventions += [
                ("kv_010", layers, steps, "KV", .10), ("kv_100", layers, steps, "KV", 1.0),
                ("kv_early_layer", (4,), steps, "KV", .30), ("kv_late_layer", (24,), steps, "KV", .30),
                ("kv_early_steps", layers, range(3), "KV", .30), ("kv_late_steps", layers, range(7,10), "KV", .30),
            ]
        variants += [(name, Intervention(ll,ss,kk,rr), z) for name,ll,ss,kk,rr in interventions]
    for name, injector, latent in variants:
        exp.arch.install_future_kv_injector(injector)
        result, trace = exp.run(payload, latent, clean)
        if isinstance(injector, Intervention):
            trace["interventions"] = injector.events
        store(out,name,result,trace,baseline)
        print(args.case,name,trace["delta"],flush=True)
    if not args.quick:
        exp.engine._dit_cache = DiTVelocityCache(cosine_threshold=.99,max_consecutive_skips=3)
        for name, latent in [("cache_off_latent", None), ("cache_guard_active", z)]:
            exp.arch.install_future_kv_injector(motion)
            result, trace = exp.run(payload,latent,clean,compile_sentinel=latent is not None)
            store(out,name,result,trace,baseline)
        export_predictions(exp.arch,out, ["baseline","kv_030","kv_100","sfmi"], prefix)
    server.shutdown()


if __name__ == "__main__":
    main()
