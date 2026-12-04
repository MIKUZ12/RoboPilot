"""Evaluate a saved action-only v2 checkpoint on v4's fixed extra Val windows."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from idm_book_data import ROOT, first_close, write_json
sys.path.insert(0,str(ROOT/"code/OpenWAM/scripts"))
from finetune_asymmetric_libero_idm import AsymmetricIDM, LiberoWindows, get_window


def main(run, step):
    base=run.parent
    specs=json.loads((run/"validation_protocol.json").read_text())["extra"]
    checkpoint=base/"ft_v2"/f"action_expert_step_{step:04}.pt"
    data=LiberoWindows(ROOT/"dataset",base/"split.json")
    torch.set_num_threads(4)
    model=AsymmetricIDM(ROOT/"ckpt/OpenWAM-IDM-Mixed-CF64k")
    assert model.load_expert(checkpoint)==step
    model.pipeline.eval().requires_grad_(False)
    rows=[]
    try:
        with torch.inference_mode():
            for spec in specs:
                assert [spec["task"],spec["episode"]] in data.splits["val"]["experts"]
                w=get_window(data,spec)
                output=model.infer(model.encode(w.views),w.state)
                rows.append(dict(**spec,first_false=bool(output[0,6]>0 and w.actions[0,6]<0),
                                 false_steps=int(((output[:,6]>0)&(w.actions[:,6]<0)).sum()),
                                 true_open_steps=int((w.actions[:,6]<0).sum()),
                                 predicted_close=first_close(output),true_close=first_close(w.actions),
                                 gripper_mae=float(np.abs(output[:,6]-w.actions[:,6]).mean())))
    finally:
        data.close()
    write_json(f"v2_control_{step:04}.json",dict(step=step,rows=rows),run)
    print("Control complete",step,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("run",type=Path)
    ap.add_argument("step",type=int)
    options=ap.parse_args()
    main(options.run,options.step)
