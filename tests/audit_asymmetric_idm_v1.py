"""Read the v1 logs and compare saved endpoints without optimizer updates."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"code/OpenWAM/scripts"))
from finetune_asymmetric_libero_idm import AsymmetricIDM, EncodedWindows, LiberoWindows, write_result
from finetune_asymmetric_libero_idm_v2 import action_record, summarize_records, window_phases

BASE = ROOT/"experiments/idm-asymmetric-r1"
V1 = BASE/"ft60"
OUT = BASE/"ft_v2/audit"
CHECKPOINT = ROOT/"ckpt/OpenWAM-IDM-Mixed-CF64k"


def load(path):
    return json.loads(path.read_text())


def ledger(data, history, panel):
    sequences = {}

    def labels(s):
        key = (s["source"],s["task"],s["episode"])
        if key not in sequences:
            sequences[key]=data.action_sequence(*key)
        return sequences[key]

    phase = []
    preclose = []
    for s in panel:
        a = labels(s)[:,6] > 0
        phases = window_phases(a)
        phase.append(str(phases[s["start"]]))
        preclose.append(not a[:s["start"]+16].any() and a[s["start"]+16:].any())
    vals = []
    for v in history["validation"]:
        rows = v["windows"]
        assert all(all(row[k] == spec[k] for k in spec) for row,spec in zip(rows,panel,strict=True))
        cats = {k:[r for r,p in zip(rows,phase) if p == k] for k in set(phase)}
        cats["open_before_first_close"] = [r for r,b in zip(rows,preclose) if b]
        vals.append(dict(step=v["step"], phases={k:dict(n=len(rs),gripper=float(np.mean([r["gripper"] for r in rs])),
                                                        z=float(np.mean([r["z"] for r in rs]))) for k,rs in cats.items() if rs}))
    assert len(history["updates"]) == 60
    smoke = load(BASE/"smoke_after_controls.json")
    bounds = [7*loss for loss in smoke["overfit_losses"]]
    train = [s for r in history["updates"] for s in r["windows"]]
    raw_scale = {}
    for name,specs in (("train",train),("val",panel)):
        target=np.concatenate([labels(s)[s["start"]:s["start"]+16] for s in specs])
        raw_scale[name]=dict(steps=len(target),mean_absolute_label=np.abs(target).mean(axis=0,dtype=np.float64).tolist())
    losses=[r["mean_loss"] for r in history["updates"]]
    output = dict(val=vals, counts=dict(Counter(phase)),pre_first_close=int(sum(preclose)),
                  dimension_order=["x","y","z","rx","ry","rz","gripper"], smoke_flow_axis_upper_bounds=bounds,
                  raw_label_scale=raw_scale,original_train_flow_first10=float(np.mean(losses[:10])),
                  original_train_flow_last10=float(np.mean(losses[-10:])),
                  recorded_training_keys=list(history["updates"][0]),recorded_validation_keys=list(history["validation"][0]["windows"][0]),
                  smoke_saved_keys=list(smoke))
    write_result(OUT/"ledger.json",output)
    print("VAL LOGS",vals[0],vals[-1], "smoke final dimension upper bound",bounds[-1],flush=True)


def endpoint(step, workers, data, history, panel):
    model = AsymmetricIDM(CHECKPOINT)
    if step:
        assert model.load_expert(V1/f"action_expert_step_{step:03}.pt") == step
    if step == 0:
        w = data.expert(9,4,32)
        z = model.encode(w.views)
        torch.manual_seed(173)
        with torch.no_grad():
            loss,_,_,axis = model.forward(z,w,with_breakdown=True)
        original = load(BASE/"smoke_after_controls.json")["overfit_losses"]
        assert abs(float(loss)-original[0]) < 1e-5 and abs(float(axis.mean())-float(loss)) < 1e-5
        bound = 7*original[-1]
        write_result(OUT/"smoke_dimension_bound.json",dict(initial=axis.tolist(),mean=float(loss),
                     last_gripper_flow_upper_bound=bound, decrease_proved=float(axis[-1])>bound,
                     truth_gripper=w.actions[:,6].tolist(), original_scalar=original))
        print("SMOKE FLOW",axis.tolist(),"final bound",bound,flush=True)
    for m in model.action_modules:
        m.eval()
    train_specs = [s for item in history["updates"] for s in item["windows"]]
    specs = panel+train_specs
    dataset = EncodedWindows(specs,ROOT/"dataset",BASE/"split.json",CHECKPOINT)
    loader = torch.utils.data.DataLoader(dataset,batch_size=None,num_workers=workers,multiprocessing_context="spawn",
                                        prefetch_factor=1,shuffle=False)
    val,train=[],[]
    for i,(z,state,actions) in enumerate(loader):
        r=action_record(specs[i],model.infer(z.to("cuda"),state.numpy()),actions.numpy())
        if i<len(panel):
            old=next(v for v in history["validation"] if v["step"]==step)["windows"][i]
            assert abs(r["mae"][2]-old["z"])<1e-5 and abs(r["mae"][6]-old["gripper"])<1e-5
            val.append(r)
            if len(val)==len(panel):
                write_result(OUT/f"val_{step:03}.json",dict(summary=summarize_records(val),windows=val))
                print("VAL ENDPOINT",step,summarize_records(val),flush=True)
        else:
            train.append(r)
            if len(train)%50==0:
                print("TRAIN INFERENCE",step,len(train),flush=True)
    write_result(OUT/f"train_{step:03}.json",dict(summary=summarize_records(train),windows=train))
    print("COMPLETED",step,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["ledger","endpoint"])
    parser.add_argument("--step",type=int,default=0,choices=[0,60])
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    data=LiberoWindows(ROOT/"dataset",BASE/"split.json")
    try:
        history=load(V1/"history.json")
        panel=load(V1/"val_panel.json")
        if args.mode=="ledger":
            ledger(data,history,panel)
        else:
            endpoint(args.step,args.workers,data,history,panel)
    finally:
        data.close()
