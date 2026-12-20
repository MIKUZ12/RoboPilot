"""CPU check of projection layout, per-group AdamW updates, and state restore."""
from pathlib import Path
from copy import deepcopy
import torch
from torch import nn
import yaml

from .model import expand_world, sep_parameters
from .motion import MotionInjector
from .spatial import RGB, WORLD
from .train import make_optimizer


def tiny_model(split):
    m = nn.Module()
    m.mode = "joint"
    m.injector = MotionInjector(30, 4, 8)
    m.native = nn.Module()
    m.native.video_backbone = nn.Module()
    dit = m.native.video_backbone.dit = nn.Module()
    dit.patch_embedding = nn.Conv3d(RGB, 8, (1, 2, 2), stride=(1, 2, 2))
    dit.head = nn.Module()
    dit.head.head = nn.Linear(8, 4 * RGB)
    expand_world(dit, split)
    return m


def check():
    cfg = yaml.safe_load(Path(__file__).with_name("sep_v37.yaml").read_text())
    tr = cfg["training"]
    split = cfg["model"]["split_sep_projections"]
    torch.manual_seed(37)
    model = tiny_model(split)
    torch.manual_seed(37)
    old = tiny_model(False)
    d = model.native.video_backbone.dit
    ref = old.native.video_backbone.dit
    inp, out = d.patch_embedding, d.head.head
    x, y = torch.randn(2, WORLD, 3, 4, 4), torch.randn(2, 5, 8)
    assert torch.equal(inp(x), ref.patch_embedding(x))
    assert torch.equal(out(y), ref.head.head(y))
    opt = make_optimizer(model, tr)
    base, inject, sep = opt.param_groups
    assert [g["lr"] for g in opt.param_groups] == [1e-4, 5e-4, 2e-4]
    assert set(inject["params"]) == set(model.injector.parameters())
    assert set(sep["params"]) == set(sep_parameters(d))
    assert set(base["params"]) == set(model.parameters()) - set(inject["params"]) - set(sep["params"])
    assert len(make_optimizer(old, {"lr": 1e-4}).param_groups) == 1
    # Nonzero SEP rows in every patch position must stay correctly interleaved.
    (inp(x).sum() + out(y).sum()).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in sep["params"])
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
            p.grad = torch.ones_like(p)
    opt.step()
    def delta(p, lr):
        torch.testing.assert_close(p, torch.full_like(p, -lr), rtol=1e-5, atol=1e-9)
    delta(inp.weight[:, :RGB], 1e-4)
    delta(inp.bias, 1e-4)
    delta(inp.weight[:, RGB:], 2e-4)
    for p in [out.weight, out.bias]:
        grouped = p.unflatten(0, (4, WORLD))
        delta(grouped[:, :RGB], 1e-4)
        delta(grouped[:, RGB:], 2e-4)
    for p in model.injector.parameters():
        delta(p, 5e-4)
    restored = tiny_model(split)
    restored.load_state_dict(model.state_dict(), strict=True, assign=True)
    recovered = make_optimizer(restored, tr)
    recovered.load_state_dict(deepcopy(opt.state_dict()))
    assert [g["lr"] for g in recovered.param_groups] == [1e-4, 5e-4, 2e-4]
    assert len(recovered.state) == len(list(model.parameters()))
    for a, b in zip(model.parameters(), restored.parameters(), strict=True):
        assert torch.equal(a, b) and recovered.state[b]["step"] == 1
    print("Fused forward, gradients, RGB/SEP/injector updates and AdamW restore passed.")


if __name__ == "__main__":
    check()
