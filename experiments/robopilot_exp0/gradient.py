"""Differentiate the native FM losses separately without running an optimizer."""
import argparse
import json
import random
import time

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf

from steer_s1.dataloader.robodojo_bbox import RoboDojoBBoxDataset
from steer_s1.model.architectures.dual_system.future_kv_injector import FutureKVMotionInjector

from .inference import CKPT_ROOT, RUN, clean_tensor, configure, tensor_digest, write_json


def get_sample(task, index):
    cfg = OmegaConf.load(CKPT_ROOT / "Steer-S1-RoboDojo/config.yaml").dataloader
    opts = OmegaConf.to_container(cfg.visual_prompt, resolve=True)
    opts["post_render_augmentation"]["probability"] = 0.
    dataset = RoboDojoBBoxDataset(
        RUN / "inputs/robodojo/RoboDojo_hdf5_synced",
        task_name=task, bbox_root=RUN / "inputs/robodojo/sam3_dojo_export",
        normalization_stats_path=CKPT_ROOT / "Steer-S1-RoboDojo/normalization_stats.npy",
        unify_action_map=list(cfg.unify_action_map),
        history={"enabled": True, "frames": 8, "stride": 25},
        visual_prompt=opts, spatial_condition_augment=False, gripper_phase_sampling=None,
        text_dropout_probability=0., color_jitter=None,
    )
    py_state, np_state = random.getstate(), np.random.get_state()
    clean_sample = dataset._base_sample(index)
    random.setstate(py_state)
    np.random.set_state(np_state)
    sample = dataset[index]
    ep, start = dataset._window_index[index]
    with h5py.File(dataset._episode_files[ep], "r") as handle:
        head = dataset._frame(handle, "cam_head", start)
    return sample, clean_sample, head, {"task": task, "episode_index": ep, "start_frame": start,
                                        "dataset_index": index, "prompt": sample["prompt"]}


def grad_stats(grad):
    if grad is None:
        return {"l2": 0., "nonzero": 0, "finite": True, "connected": False}
    grad = grad.detach().float()
    return {
        "l2": float(grad.norm()), "nonzero": int(torch.count_nonzero(grad)),
        "finite": bool(torch.isfinite(grad).all()), "connected": True,
    }


def audit_rgb(sample, clean, out, task):
    record = {"spatial": sample["visual_prompt_spatial"], "trajectory": sample["visual_prompt_traj"],
              "history_indices_match": list(sample["history_indices"]) == list(clean["history_indices"])}
    for key in ("video", "history_video", "target_video"):
        if key not in sample:
            continue
        record[key] = {"frames": len(sample[key]), "mean_absolute_pixel_difference": []}
        base_frames = clean.get(key, clean["video"])
        for raw, guided in zip(base_frames, sample[key]):
            a = np.asarray(raw).astype(np.float32)
            b = np.asarray(guided).astype(np.float32)
            record[key]["mean_absolute_pixel_difference"].append(float(np.abs(a-b).mean()))
        if sample[key]:
            sample[key][0].save(out / f"{task}-{key}-first.png")
            sample[key][-1].save(out / f"{task}-{key}-last.png")
    clean["video"][0].save(out / f"{task}-clean-first.png")
    record["sample_keys"] = sorted(sample)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--tasks", nargs="+", default=["organize_table", "classify_objects"])
    args = parser.parse_args()
    torch.manual_seed(701)
    server = configure("Steer-S1-RoboDojo", "cuda:0")
    arch = server.engine.architecture
    arch.requires_grad_(False)
    frozen = {name: (param, param._version, param.data_ptr())
              for name, param in arch.named_parameters()}
    injector = FutureKVMotionInjector(width=3072, layers=(4, 14, 24), scale=.25).to(arch.device)
    arch.install_future_kv_injector(injector)
    arch.init_training_schedulers()
    arch.set_training_runtime(use_gradient_checkpointing=not args.no_gradient_checkpointing)
    arch.train()
    for module in (arch.video_backbone.vae, arch.video_backbone.text_encoder):
        module.eval()
    out = RUN / "results" / "gradient"
    out.mkdir(exist_ok=True)
    named_trainable = dict(injector.named_parameters())
    losses = {}
    originals = {}
    for branch in ("action", "video"):
        attr = f"_compute_{branch}_loss"
        orig = getattr(arch, attr)
        originals[attr] = orig

        def capture(*items, branch=branch, orig=orig, **kwargs):
            value = orig(*items, **kwargs)
            losses[branch] = value
            return value

        setattr(arch, attr, capture)
    results = []
    for index, task in enumerate(args.tasks):
        random.seed(191 + index)
        np.random.seed(191 + index)
        sample, clean, head, sample_info = get_sample(task, 96)
        clean_rgb = clean_tensor(head)
        sample_info["clean_sha256"] = tensor_digest(clean_rgb)
        sample_info["render_audit"] = audit_rgb(sample, clean, out, task)
        inputs = arch.prepare_inputs([sample])
        sample_info["input_tensors"] = {k: list(v.shape) for k, v in inputs.items() if torch.is_tensor(v)}
        z = torch.randn(1, 32, generator=torch.Generator().manual_seed(701)).to(arch.device).requires_grad_()
        named_inputs = {**named_trainable, "latent": z}
        obj = {}
        for branch in ("action", "video"):
            torch.manual_seed(178 + index)
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            logged = arch.compute_loss(**inputs, motion_latent=z, motion_clean_rgb=clean_rgb)
            torch.cuda.synchronize()
            forward_seconds = time.perf_counter() - begin
            forward_peak = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            grads = torch.autograd.grad(losses[branch], tuple(named_inputs.values()), allow_unused=True)
            torch.cuda.synchronize()
            obj[branch] = {
                "loss": float(losses[branch].detach()),
                "native_diagnostics_detached": not logged[f"loss_{branch}"].requires_grad,
                "forward_seconds": forward_seconds, "backward_seconds": time.perf_counter() - begin,
                "memory_before_bytes": baseline, "forward_peak_bytes": forward_peak,
                "backward_peak_bytes": torch.cuda.max_memory_allocated(),
                "grads": {name: grad_stats(grad) for name, grad in zip(named_inputs, grads)},
                "kv_gradients": {
                    name: {label: grad_stats(grad[i]) for i, label in enumerate(("K", "V"))}
                    for name, grad in zip(named_inputs, grads)
                    if name.startswith("directions.") and grad is not None
                },
            }
            print(task, branch, obj[branch]["loss"], obj[branch]["grads"]["latent"], flush=True)
            del logged, grads
            losses.clear()
        sample_info["branches"] = obj
        results.append(sample_info)
        write_json(out / f"{task}.json", sample_info)
    summary = {
        "total_frozen_params": sum(param.numel() for param, _, _ in frozen.values()),
        "frozen_tensors": len(frozen),
        "frozen_violation": [name for name, (param, version, ptr) in frozen.items()
                             if param.requires_grad or param.grad is not None
                             or param._version != version or param.data_ptr() != ptr],
        "injector_params": sum(param.numel() for param in named_trainable.values()),
        "with_gradient_checkpointing": not args.no_gradient_checkpointing,
        "samples": results,
    }
    write_json(out / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}), flush=True)
    for key, original in originals.items():
        setattr(arch, key, original)
    server.shutdown()


if __name__ == "__main__":
    main()
