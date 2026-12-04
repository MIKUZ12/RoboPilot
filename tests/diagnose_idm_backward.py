"""Compare every action-expert gradient for a fixed real training window."""

import argparse
from contextlib import nullcontext
import json
import os
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from smoke_asymmetric_idm import AsymmetricIDM, LiberoWindows, OUT, ROOT, TOL, VIEWS


def backward(model, latent, window):
    model.pipeline.zero_grad(set_to_none=True)
    torch.manual_seed(173)
    inp = latent.detach().clone().requires_grad_(True)
    loss, flow, prediction = model.forward(inp, window)
    loss.backward()
    gradients = {name:p.grad.detach() for name,p in model.named.items() if p.grad is not None}
    missing=set(model.named)-set(gradients)
    assert len(model.expert_named)==825, len(model.expert_named)
    assert not missing, f"Trainable parameters disconnected from action loss: {sorted(missing)}"
    return gradients, loss.detach(), flow.detach(), prediction.detach(), inp.grad.detach()


def compare(model, left, right, win, deterministic):
    started = time.monotonic()
    with sdpa_kernel(SDPBackend.MATH) if deterministic else nullcontext():
        a, loss_a, flow_a, pred_a, in_a = backward(model, left, win)
        b, loss_b, flow_b, pred_b, in_b = backward(model, right, win)
    assert a.keys() == b.keys()
    errors = torch.stack([(a[k]-b[k]).abs().amax() for k in a])
    peaks = torch.stack([a[k].abs().amax() for k in a])
    assert torch.isfinite(errors).all() and torch.isfinite(peaks).all() and peaks.max() > 0
    diffs = dict(zip(a,errors.tolist(),strict=True))
    worst = max(diffs,key=diffs.get)
    flat_a,flat_b = a[worst].reshape(-1),b[worst].reshape(-1)
    i = int((flat_a-flat_b).abs().argmax())
    half = left.shape[-1]//2
    return dict(parameters=len(diffs), max_abs=diffs[worst], nonzero_count=sum(v>0 for v in diffs.values()),
                above_tolerance=sum(v>=TOL for v in diffs.values()), per_parameter_max_abs=diffs,
                largest=dict(name=worst,flat_index=i,original=float(flat_a[i]),comparison=float(flat_b[i])),
                loss=[float(loss_a),float(loss_b)], flow_max=float((flow_a-flow_b).abs().max()),
                action_max=float((pred_a-pred_b).abs().max()),
                wrist_input_grad_max=float(torch.maximum(in_a[:,:,1:,:,half:].abs().amax(),
                                                         in_b[:,:,1:,:,half:].abs().amax())),
                external_input_grad_max=float(in_a[:,:,1:,:,:half].abs().amax()),
                finite=True, seconds=time.monotonic()-started)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("control",choices=("same","swap"))
    args=ap.parse_args()
    deterministic=args.control=="swap"
    if deterministic:
        assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8",":16:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
    torch.set_num_threads(4)
    torch.manual_seed(173)
    dataset=LiberoWindows(ROOT/"dataset",OUT/"split.json")
    assert all([9,i] in dataset.splits["train"]["experts"] for i in (4,5))
    window=dataset.expert(9,4,32)
    donor=dataset.expert(9,5,67)
    started=time.monotonic()
    target=OUT/f"backward_{args.control}.json"
    result=dict(control=args.control,seed=173,tolerance=TOL,precision="bf16-mixed",
                deterministic=torch.are_deterministic_algorithms_enabled(),
                backend="math" if deterministic else "original automatic selection",
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),torch=torch.__version__,
                cuda=torch.version.cuda,cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                source_window=[9,4,32],donor_window=[9,5,67],status="running")
    target.write_text(json.dumps(result,indent=2)+"\n")
    try:
        model=AsymmetricIDM(ROOT/"ckpt/OpenWAM-IDM-Mixed-CF64k")
        result["trainable_params"]=sum(p.numel() for p in model.named.values())
        left=model.encode(window.views)
        right=left
        if deterministic:
            swapped={k:v.copy() for k,v in window.views.items()}
            swapped[VIEWS[1]][1:]=donor.views[VIEWS[1]][1:]
            assert np.any(swapped[VIEWS[1]][1:]!=window.views[VIEWS[1]][1:])
            right=model.encode(swapped)
        half=left.shape[-1]//2
        result["latent_max"]=dict(current=float((left[:,:,:1]-right[:,:,:1]).abs().max()),
            external=float((left[:,:,1:,:,:half]-right[:,:,1:,:,:half]).abs().max()),
            wrist=float((left[:,:,1:,:,half:]-right[:,:,1:,:,half:]).abs().max()))
        assert result["latent_max"]["current"]==result["latent_max"]["external"]==0
        assert (result["latent_max"]["wrist"]>0)==deterministic
        print("Starting paired backward",args.control,flush=True)
        result["comparison"]=compare(model,left,right,window,deterministic)
        result["status"]="measured"
        comp=result["comparison"]
        print("RESULT",args.control,comp["max_abs"],comp["largest"],"seconds",comp["seconds"],flush=True)
    finally:
        result.update(total_seconds=time.monotonic()-started,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        dataset.close()


if __name__=="__main__":
    main()
