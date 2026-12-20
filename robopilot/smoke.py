"""One read-only foundation check on real samples. No optimizer, step or save."""
import argparse
from pathlib import Path
import json

import torch
import yaml

from .foundation import load_native
from .model import RoboPilot, with_zero_prefix, sep_parameters
from .spatial import STATIC, RGB, PACKED


def compare(model, inputs, batch, baseline, world, tv, ta):
    features, layout = model.condition(batch)
    g = torch.randn((len(world), PACKED, 2, 24, 20), device=world.device, dtype=world.dtype)
    combined = torch.cat((world, with_zero_prefix(g.masked_fill(~layout.support, 0))), 1)
    v, a = model.predict(combined, inputs["actions"], tv, ta, inputs, features)
    dv = (baseline[0] - v[:, :RGB]).float().abs()
    da = (baseline[1] - a).float().abs()
    print("initial max delta RGB/action", dv.max().item(), da.max().item(), flush=True)
    assert v.shape == combined.shape and v[:, RGB:].count_nonzero() == 0
    torch.testing.assert_close(v[:, :RGB], baseline[0], rtol=0.016, atol=0.016)
    torch.testing.assert_close(a, baseline[1], rtol=0.016, atol=0.016)
    return [dv.max().item(), da.max().item()]


def run(cfg):
    from entity_dataset import EntityDataset, collate
    torch.manual_seed(350)
    ds = EntityDataset()
    # Real mixed-length batch: one active plan and a real episode tail.
    rows = [0, 577]
    samples = [ds[i] for i in rows]
    n = load_native(cfg["foundation"], checkpointing=cfg["checkpointing"])
    base = RoboPilot(n, mode="native")
    with torch.no_grad():
        inputs, _ = base.prepare(samples)
        batch = collate(samples)
        print("RGB and action", inputs["input_latents"].shape, inputs["actions"].shape,
              "segments", batch["entity_present"].sum(-1).tolist(), flush=True)
        assert torch.equal(inputs["action_is_pad"].cpu(), ~batch["action_mask"])
        z = inputs["input_latents"]
        tv, ta = z.new_tensor([500, 700]), z.new_tensor([300, 600])
        world = torch.randn_like(z)
        world[:, :, :1] = inputs["first_frame_latents"]
        baseline = base.predict(world, inputs["actions"], tv, ta, inputs, None)
        # Mode B shares the native 48-channel input/output.
        motion = RoboPilot(n, **{**cfg["model"], "mode": "motion"})
        feat, _ = motion.condition(batch)
        m = motion.predict(world, inputs["actions"], tv, ta, inputs, feat)
        for x, y in zip(m, baseline):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        del motion, base
        model = RoboPilot(n, **cfg["model"])
        delta = compare(model, inputs, batch, baseline, world, tv, ta)
    model.train()
    metrics = model(samples)
    losses = {k: float(v.detach()) for k, v in metrics.items()}
    print("smoke loss", losses, flush=True)
    assert all(torch.isfinite(v).all() for v in metrics.values())
    metrics["loss"].backward()
    dit = n.video_backbone.dit
    sep = sep_parameters(dit)
    checks = dict(world_in=sep[0].grad if sep else dit.patch_embedding.weight.grad[:, RGB:],
                  world_out=sep[1].grad if sep else dit.head.head.weight.grad.unflatten(0, (4, -1))[:, RGB:],
                  action=next(p.grad for p in n.action_backbone.parameters() if p.grad is not None))
    for j, layer in enumerate(model.injector.projections):
        checks[f"injector_{j}"] = layer.weight.grad
    norms = {k: float(x.float().norm()) for k, x in checks.items()}
    print("grad norms", norms, flush=True)
    assert all(0 < v < float("inf") for v in norms.values())
    assert all(p.grad is None for p in n.video_backbone.vae.parameters())
    assert all(p.grad is None for p in n.video_backbone.text_encoder.parameters())
    model.zero_grad(set_to_none=True)
    # Supply no video, labels, quality, mask for future visibility, or actions.
    obs = {k: samples[0][k] for k in STATIC + ("prompt", "proprio", "proprio_mask", "first_frame_image")}
    out = model.generate(obs, seed=350, steps=2)
    assert out["future_gpm"].shape == (1, 11, 2, 48, 40)
    assert out["action"].shape == (1, 32, 80)
    assert out["future_gpm"][..., 32:, :].count_nonzero() == 0
    assert all(out[k].isfinite().all() for k in ("future_gpm", "rgb_latents", "action"))
    prefix_error = (out["rgb_latents"][:, :, :1] - z[:1, :, :1]).abs().max().item()
    return dict(indices=rows, device=torch.cuda.get_device_name(), rgb_action_max_diff=delta,
                losses=losses, grad_norms=norms, prefix_max_diff=prefix_error,
                steps=2, optimizer_updates=0, peak_GiB=torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    print(json.dumps(run(yaml.safe_load(args.config.read_text())), indent=2))
