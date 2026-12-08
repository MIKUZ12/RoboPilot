"""Train-free raster, routing, gradient ownership and full-model zero-init checks."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import torch

from wan_v21_full_init import build
from wan_v21_heatmap import HeatmapSpatialResidual, pack_heatmaps, rasterize
from wan_v21_model import RoutedIntent, prepare_heatmap
from wan_v2_spatial import sample_video


def path_at(x, y):
    path = torch.zeros(1, 32, 6)
    path[0, :, 0] = x / 127
    path[0, :, 1] = y / 127
    path[0, -1, -1] = 1
    return path


def mixed_inputs():
    gen = torch.Generator().manual_seed(919)
    cond = RoutedIntent(
        path=path_at(9, 10), mask=torch.zeros(2,1,128,128),
        grip=torch.tensor([[1.,0.],[1.,0.]]), state=torch.zeros(2,8),
        keypoints=torch.tensor([[[21.,22.],[30.,24.]]]*2), valid=torch.ones(2,2),
        operation_mode=torch.tensor([0,3]), mode_valid=torch.ones(2,dtype=torch.bool),
        is_subtask=torch.tensor([False,True]), subtask_tokens=torch.randn(1,3,4096,generator=gen),
        subtask_mask=torch.ones(1,3,dtype=torch.bool))
    cond.validate()
    return cond


def tensor_checks(cond):
    branch = HeatmapSpatialResidual(4)
    a, b = rasterize(path_at(9,10),4), rasterize(path_at(23,10),4)
    assert a.shape == (1,3,128,128)
    ap, bp = pack_heatmaps(a), pack_heatmaps(b)
    assert ap.shape == bp.shape == (1,16,48)
    assert not torch.equal(ap[0,0],bp[0,0])
    assert not torch.equal(branch.encoder(ap)[0,0],branch.encoder(bp)[0,0])
    shifted_2px = pack_heatmaps(rasterize(path_at(11,10),4))
    assert not torch.equal(branch.encoder(ap)[0,0],branch.encoder(shifted_2px)[0,0])
    # All negative x stays offscreen; no clamping can put a unit peak at x=0.
    assert rasterize(path_at(-12,10),4).max() < .02
    polyline = path_at(9,10)
    polyline[0,:,0] = torch.linspace(9,110,32) / 127
    hm = rasterize(polyline,4)
    assert hm[0,0,10,55] == 1 and hm[0,1,10,9] == 1 and hm[0,2,10,110] == 1
    assert hm[0,1,10,110] < .01 and hm[0,2,10,9] < .01
    # Explicit raster cell mapping through space-to-depth, across all 16 patches.
    for y in range(4):
        for x in range(4):
            pixels = torch.zeros(1,3,128,128)
            pixels[:,1,y*32+8:y*32+16,x*32+16:x*32+24] = 1
            packed = pack_heatmaps(pixels)
            assert packed.sum() == 1 and packed[0,y*4+x,16+4+2] == 1

    inputs = prepare_heatmap(cond,4)
    assert inputs.path_rows.tolist() == [0]
    text_only = replace(cond,path=cond.path[:0],mask=cond.mask[1:],grip=cond.grip[1:],
                        state=cond.state[1:],keypoints=cond.keypoints[1:],valid=cond.valid[1:],
                        operation_mode=cond.operation_mode[1:],mode_valid=cond.mode_valid[1:],
                        is_subtask=cond.is_subtask[1:])
    text_only.validate()
    text_heatmap = prepare_heatmap(text_only,4)
    assert not text_heatmap.path_rows.numel() and not text_heatmap.patches.numel()
    h = torch.zeros(2,160,3072)
    assert torch.equal(h,branch.inject(h,branch.encoder(inputs.patches),inputs.path_rows,0))
    # Use a deliberately nonzero projection to prove spatial support and text gating.
    with torch.no_grad():
        branch.projections[0].bias.fill_(1)
    z = branch.inject(h,branch.encoder(inputs.patches),inputs.path_rows,0)
    ext = z[0,32:].reshape(4,4,8,3072)
    assert torch.all(ext[:,:,:4] == 1) and not ext[:,:,4:].any()
    assert not z[0,:32].any() and not z[1].any()
    first = branch.projections[0]
    text_grad, = torch.autograd.grad(z[1].sum(), first.bias, retain_graph=True)
    path_grad, = torch.autograd.grad(z[0].sum(), first.bias)
    assert not text_grad.any() and torch.all(path_grad > 0)
    return dict(raster_shape=list(a.shape), packed_shape=list(ap.shape),
                same_patch_position_distinct=True, offscreen_unchanged=True,
                raster_patch_mapping_verified=True, text_only_no_heatmaps=True,
                anchor_wrist_subtask_support_zero=True, path_only_gradient=True)


def real_checks(cfg,cond):
    start = time.monotonic()
    _,pipe,video,action,vg,ag = build(cfg,torch.device("cpu"))
    heatmap = video.heatmap_spatial
    n = {k:sum(p.numel() for p in v) for k,v in (vg|ag).items()}
    assert n["video_heatmap"] == 5_950_592 and sum(n.values()) == 7_614_168_519
    heat_ids = {id(p) for p in heatmap.parameters()}
    assert heat_ids == {id(p) for p in vg["video_heatmap"]}
    assert heat_ids.isdisjoint(id(p) for p in action.parameters())
    assert all(not p.requires_grad for module in (
        pipe.visual_tower.frontend.reference_assets.vae,
        pipe.visual_tower.frontend.reference_assets.text_encoder) for p in module.parameters())
    video.eval(); action.eval()
    gen = torch.Generator().manual_seed(1919)
    anchor = torch.randn(2,48,1,8,16,generator=gen,dtype=torch.bfloat16)
    noise = torch.randn(2,48,4,8,16,generator=gen,dtype=torch.bfloat16)
    noisy_action = torch.randn(2,16,7,generator=gen)
    ts = torch.full((2,16),450.)
    inputs = prepare_heatmap(cond,4)

    def forward(enabled):
        video.heatmap_spatial = heatmap if enabled else None
        flows = []
        def f(z,t,capture):
            flow, kv = video(anchor,z,t,cond,capture=capture,heatmap=inputs)
            flows.append(flow)
            return flow,kv
        with torch.no_grad(), torch.autocast("cpu",dtype=torch.bfloat16):
            _,cache = sample_video(f,noise,prefix_only=True)
            assert len(cache) == 30 and all(not t.requires_grad and t.grad_fn is None for layer in cache for t in layer)
            a = action(noisy_action,ts,cond.state,cache,cond)
        return flows,cache,a

    original = forward(False)
    print("Full fixed-noise forward complete",flush=True)
    proposed = forward(True)
    print("V2.1+ fixed-noise forward complete",flush=True)
    def diff(x,y):
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        assert torch.equal(x,y)
        return float((x.float()-y.float()).abs().max())
    return dict(parameter_groups=n, video_flow_max_abs=[diff(a,b) for a,b in zip(original[0],proposed[0],strict=True)],
                kv_max_abs=[[diff(a,b) for a,b in zip(x,y,strict=True)]
                            for x,y in zip(original[1],proposed[1],strict=True)],
                action_flow_max_abs=diff(original[2],proposed[2]),
                no_grad_kv_verified=True, heatmap_video_optimizer_only=True,
                device="CPU BF16 autocast, full 30-layer Video and Action models",
                seconds=time.monotonic()-start)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("config",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--threads",type=int,default=10)
    p.add_argument("--tensor-only",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    c=mixed_inputs()
    report={"tensors":tensor_checks(c)}
    print("Raster, patch mapping and PATH gradient checks passed",flush=True)
    if not a.tensor_only:
        report["model"]=real_checks(json.loads(a.config.read_text()),c)
    a.output.write_text(json.dumps(report,indent=2)+"\n")
