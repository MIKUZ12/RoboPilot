"""Full-size, train-only local IDM wrist-swap and fixed-noise optimization checks."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from idm_book_data import ROOT

sys.path.insert(0, str(ROOT/"code/OpenWAM/scripts"))
from finetune_asymmetric_libero_idm import AsymmetricIDM, LiberoWindows, VIEWS


OUT = ROOT/"experiments/idm-asymmetric-r1"
TOL = 1e-6


def emit(report):
    name = "smoke_after_controls.json" if report.get("continued_after_controls") else "smoke.json"
    (OUT/name).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


def paired_controls_pass():
    same, swap = (json.loads((OUT/f"backward_{mode}.json").read_text()) for mode in ("same","swap"))
    assert same["status"] == swap["status"] == "measured"
    assert not same["deterministic"] and swap["deterministic"] and swap["backend"] == "math"
    a, b = same["comparison"], swap["comparison"]
    reference = json.loads((OUT/"smoke.json").read_text())["invariance"]["expert_gradient_max"]
    assert a["parameters"] == b["parameters"] == 825 and a["finite"] and b["finite"]
    assert reference/4 <= a["max_abs"] <= reference*4
    assert all(b[key] < TOL for key in ("max_abs","action_max","flow_max","wrist_input_grad_max"))
    assert b["external_input_grad_max"] > 0 and swap["latent_max"]["wrist"] > 0
    return dict(same_input_max=a["max_abs"], deterministic_swap_max=b["max_abs"])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--after-controls",action="store_true")
    args=parser.parse_args()
    gate=paired_controls_pass() if args.after_controls else None
    torch.set_num_threads(4)
    torch.manual_seed(173)
    start = time.monotonic()
    data = LiberoWindows(ROOT/"dataset",OUT/"split.json")
    assert all([9,i] in data.splits["train"]["experts"] for i in (4,5))
    win = data.expert(9,4,32)
    donor = data.expert(9,5,67)
    swapped = {k:v.copy() for k,v in win.views.items()}
    swapped[VIEWS[1]][1:] = donor.views[VIEWS[1]][1:]
    assert np.any(swapped[VIEWS[1]][1:] != win.views[VIEWS[1]][1:])
    cf_id = data.splits["train"]["samples"][0]
    cf = data.counterfactual(cf_id,12)
    cfg = dict(tolerance=TOL,seed=173,book_train_demos=[4,5],cf_train_sample=cf_id,
               optimizer="AdamW",lr=2e-6,microbatch=1,updates=8,
               overfit_rule="finite; final < first; last-three median < first-three median; at least 5/8 steps decrease")
    report = dict(status="running",protocol=cfg,continued_after_controls=args.after_controls,gate=gate)
    emit(report)
    try:
        model = AsymmetricIDM(ROOT/"ckpt/OpenWAM-IDM-Mixed-CF64k")
        named = model.named
        report.update(trainable_params=sum(p.numel() for p in named.values()),parameter_tensors=len(named),
                      frozen_vae_params=sum(p.numel() for p in model.assets.vae.parameters()),
                      frozen_pipeline_params=sum(p.numel() for p in model.pipeline.parameters() if not p.requires_grad),
                      gpu=torch.cuda.get_device_name(),task_text=None)
        print("PARAMETERS",report,flush=True)
        emit(report)
        x, y = model.encode(win.views),model.encode(swapped)
        w = x.shape[-1]//2
        report["latent_diffs"] = dict(current=float((x[:,:,:1]-y[:,:,:1]).abs().max()),
            future_external=float((x[:,:,1:,:,:w]-y[:,:,1:,:,:w]).abs().max()),
            future_wrist=float((x[:,:,1:,:,w:]-y[:,:,1:,:,w:]).abs().max()))
        assert report["latent_diffs"]["future_wrist"] > TOL

        def backwards(latent, window=win):
            model.pipeline.zero_grad(set_to_none=True)
            torch.manual_seed(173)
            inputs=latent.detach().clone().requires_grad_(True)
            loss, flow, prediction = model.forward(inputs,window)
            loss.backward()
            assert inputs.grad is not None
            return float(loss.detach()),flow.detach(),prediction.detach(),inputs.grad.detach()

        if not args.after_controls:
            verify_original_invariance(backwards,x,y,w,named,report)
        cf_loss,*_ = backwards(model.encode(cf.views),cf)
        assert np.isfinite(cf_loss)
        report["cf_smoke_loss"]=cf_loss
        opt=torch.optim.AdamW(named.values(),lr=cfg["lr"],weight_decay=0,fused=True)
        losses=[]
        for i in range(9):
            loss,*_ = backwards(x)
            norm=torch.nn.utils.clip_grad_norm_(named.values(),1.0,error_if_nonfinite=True)
            losses.append(loss)
            print("SMOKE",i,"loss",loss,"gradient_norm",float(norm),flush=True)
            report["overfit_losses"]=losses
            emit(report)
            if i<8:
                opt.step()
        assert np.isfinite(losses).all() and losses[-1]<losses[0]
        assert np.median(losses[-3:])<np.median(losses[:3]) and np.sum(np.diff(losses)<0)>=5
        report["status"]="pass"
    except BaseException as exc:
        report.update(status="stopped",error=f"{type(exc).__name__} {exc}")
        raise
    finally:
        report.update(peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                      elapsed_seconds=time.monotonic()-start)
        emit(report)
        data.close()


def verify_original_invariance(backwards,x,y,w,named,report):
    loss0,f0,p0,g0 = backwards(x)
    original = {k:v.grad.detach().cpu() for k,v in named.items() if v.grad is not None}
    loss1,f1,p1,g1 = backwards(y)
    assert set(original) == {k for k,v in named.items() if v.grad is not None}
    maximum = torch.tensor(0., device="cuda")
    finite,nonzero = torch.tensor(True,device="cuda"),torch.tensor(False,device="cuda")
    for k,grad in original.items():
        compare=named[k].grad
        delta=(compare-grad.to(compare.device)).abs().amax()
        maximum=torch.maximum(maximum,delta)
        finite &= torch.isfinite(delta)
        nonzero |= compare.abs().amax() > 0
    report["invariance"] = dict(loss_original=loss0,loss_swapped=loss1,
        flow_max=float((f0-f1).abs().max()),prediction_max=float((p0-p1).abs().max()),
        expert_gradient_max=float(maximum),gradient_tensors=len(original),finite=bool(finite),
        nonzero=bool(nonzero),future_wrist_latent_gradient_max=float(max(
            g0[:,:,1:,:,w:].abs().max(),g1[:,:,1:,:,w:].abs().max())),
        future_external_latent_gradient_max=float(g0[:,:,1:,:,:w].abs().max()))
    inv=report["invariance"]
    print("INVARIANCE",inv,flush=True)
    emit(report)
    assert finite and nonzero and all(inv[k] <= TOL for k in
        ("flow_max","prediction_max","expert_gradient_max","future_wrist_latent_gradient_max"))
    assert inv["future_external_latent_gradient_max"]>0 and np.isfinite([loss0,loss1]).all()


if __name__ == "__main__":
    main()
