"""Check native training and KV sampling with rank-eight video projections on Train only."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from diagnose_idm_backward import compare
from smoke_asymmetric_idm import AsymmetricIDM, LiberoWindows, ROOT, OUT, TOL, VIEWS
from finetune_asymmetric_libero_idm import write_result


def main(v2,output):
    assert json.loads((v2/"test/decision.json").read_text())["disposition"]=="B"
    h=json.loads((v2/"history.json").read_text())
    assert h["status"]=="complete"
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8",":16:8")
    torch.set_num_threads(4)
    torch.manual_seed(173)
    data=LiberoWindows(ROOT/"dataset",OUT/"split.json")
    try:
        assert all([9,i] in data.splits["train"]["experts"] for i in (4,5))
        w=data.expert(9,4,32)
        donor=data.expert(9,5,67)
        model=AsymmetricIDM(ROOT/"ckpt/OpenWAM-IDM-Mixed-CF64k")
        model.load_expert(v2/h["best_checkpoint"])
        original=model.encode(w.views)
        changed={k:v.copy() for k,v in w.views.items()}
        changed[VIEWS[1]][1:]=donor.views[VIEWS[1]][1:]
        swapped=model.encode(changed)
        half=original.shape[-1]//2
        difference=(original-swapped).abs()
        assert float(difference[:,:,:1].max())==float(difference[:,:,1:,:,:half].max())==0
        assert float(difference[:,:,1:,:,half:].max())>0
        reference=model.infer(original,w.state)
        model.enable_video_lora()
        zero=model.infer(original,w.state)
        assert len(model.video_adapters)==30 and len(model.adapter_named)==60
        assert np.array_equal(reference,zero)
        # Temporary perturbation in this disposable model tests actual adapter participation in both paths.
        # The formal trainer creates fresh zero-up adapters over the selected v2 checkpoint.
        with torch.no_grad():
            torch.manual_seed(1319)
            for adapter in model.video_adapters:
                adapter.up.normal_(std=.01)
        moved=model.infer(original,w.state)
        moved_swap=model.infer(swapped,w.state)
        changed_prediction=float(np.abs(moved-reference).max())
        assert changed_prediction>1e-5 and np.max(np.abs(moved-moved_swap))<TOL
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        comparison=compare(model,original,swapped,w,True)
        assert all(comparison[k]<TOL for k in ("max_abs","action_max","flow_max","wrist_input_grad_max"))
        assert comparison["external_input_grad_max"]>0
        adapter_gradient=max(float(p.grad.abs().max()) for p in model.adapter_named.values())
        assert adapter_gradient>0 and np.isfinite(adapter_gradient)
        report=dict(status="pass",v2_initial_step=h["best_step"],train_demos=[4,5],optimizer_updates=0,
                    base_video_and_vae_frozen=True,task_text=None,config=model.adapter_spec,
                    action_params=sum(p.numel() for p in model.expert_named.values()),
                    adapter_params=sum(p.numel() for p in model.adapter_named.values()),
                    zero_adapter_action_delta=float(np.max(np.abs(reference-zero))),
                    nonzero_adapter_action_delta=changed_prediction,
                    nonzero_adapter_wrist_swap_action_delta=float(np.abs(moved-moved_swap).max()),
                    max_adapter_gradient=adapter_gradient,comparison=comparison,
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        write_result(output/"lora_mask_check.json",report)
        print("PASS",model.adapter_spec,report["adapter_params"],comparison["max_abs"],changed_prediction,flush=True)
    finally:
        data.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("v2",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    main(args.v2,args.output)
