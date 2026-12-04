"""Measure translation prediction error before closing on the locked book Val panel."""
import json

import numpy as np
import torch

from eval_asymmetric_idm import TrainedBookPolicy
from idm_book_data import Demo, HORIZON, ROOT, SEED, first_close, write_json


BASE = ROOT / "experiments/idm-asymmetric-r1"
OUT = BASE / "val_spatial_drift_v2/offline"
EPISODES = (14, 22, 43)
SEGMENTS = ((0, 4), (4, 8), (8, 16))


def measure(pred, truth):
    """Equal weight per predicted step for errors, net expert travel weight for ratios."""
    error = pred - truth
    net = truth.sum(axis=1)
    pred_net = pred.sum(axis=1)
    length = np.linalg.norm(net, axis=1)
    # Exact zero displacement supplies no direction or weight.
    direction = np.divide(net, length[:, None], out=np.zeros_like(net), where=length[:, None] > 0)
    den = np.abs(net).sum(axis=0)
    return dict(n_blocks=len(net), n_actions=truth.shape[0]*truth.shape[1],
                mae=np.abs(error).mean(axis=(0, 1)).tolist(), bias=error.mean(axis=(0, 1)).tolist(),
                mae3=np.linalg.norm(error, axis=2).mean(),
                axis_projection_ratio=(np.sum(pred_net*np.sign(net), axis=0)/den).tolist(),
                vector_projection_ratio=float((pred_net*direction).sum()/length.sum()),
                expert_axis_travel=den.tolist(), expert_vector_travel=float(length.sum()))


def standard_segments(rows):
    p=np.asarray([r["prediction"] for r in rows], dtype=float)
    g=np.asarray([r["expert"] for r in rows], dtype=float)
    return {f"{lo}-{hi-1}":measure(p[:,lo:hi],g[:,lo:hi]) for lo,hi in SEGMENTS}


def matched_phases(rows):
    """Compare predictions for the same four expert actions from four block origins."""
    by_key={(r["episode"],r["start"]):r for r in rows}
    pred=[[] for _ in range(4)]
    target=[]
    anchors=[]
    for (ep,t),current in sorted(by_key.items()):
        if not all((ep,t-offset) in by_key for offset in (4,8,12)):
            continue
        g=np.asarray(current["expert"][:4])
        for i,offset in enumerate((0,4,8,12)):
            row=by_key[ep,t-offset]
            np.testing.assert_array_equal(row["expert"][offset:offset+4],g)
            pred[i].append(row["prediction"][offset:offset+4])
        target.append(g)
        anchors.append([ep,t])
    last=pred[2]+pred[3]
    return dict(expert_4step_anchors=anchors,unique_actions=len(target)*4,segments={
        "0-3":measure(np.asarray(pred[0]),np.asarray(target)),
        "4-7":measure(np.asarray(pred[1]),np.asarray(target)),
        "8-15":measure(np.asarray(last),np.asarray(target+target))})


@torch.inference_mode()
def main():
    locked=json.loads((BASE/"zero_diagnosis/panel/independent_val.json").read_text())["windows"]
    assert {w["episode"] for w in locked if w["kind"]=="val_far"}==set(EPISODES)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    model=TrainedBookPolicy(BASE/"ft_v2/action_expert_step_1100.pt")
    assert model.step==1100
    all_rows=[]
    for ep in EPISODES:
        demo=Demo(ep)
        aligned=demo.actions[1:]
        first=first_close(aligned)
        assert first is not None and (aligned[:first,6]<0).all()
        rows=[]
        for t in range(3, first-HORIZON+1, 4):
            truth=aligned[t:t+HORIZON]
            assert (truth[:,6]<0).all() and len(truth)==HORIZON
            latent=model.encode(demo.current(t),demo.future_views(t))
            action=model.infer(latent,demo.proprio[t],"B2-FT",t//HORIZON)
            rows.append(dict(episode=ep,start=t,expert=truth[:,:3].tolist(),
                             prediction=action[:,:3].tolist()))
        write_json(f"demo_{ep}.json",dict(first_close=first,rows=rows),OUT)
        print("complete",ep,first,len(rows),flush=True)
        all_rows.extend(rows)
    primary=[r for r in all_rows if (r["start"]-3)%HORIZON==0]
    common=set.intersection(*[{r["start"] for r in primary if r["episode"]==ep} for ep in EPISODES])
    output=dict(seed=SEED,seed_chunk="floor(t/16)",v2_step=model.step,
        unit="Raw normalized XYZ translation commands per 20 Hz step, before simulator clipping.",
        note="Primary uses non-overlapping complete blocks at 3+16k before first close. "
             "The same absolute four expert actions are also forecast at four origins 3+4k. "
             "The 8-15 matched result pools offsets 8-11 and 12-15 at equal weight.",
        ratio="For each segment sum predicted and expert XYZ steps into P and G. "
              "Vector=sum(P dot unit(G))/sum(norm(G)); axis=sum(Pi*sign(Gi))/sum(abs(Gi)).",
        primary_anchor_by_episode={ep:[r["start"] for r in primary if r["episode"]==ep] for ep in EPISODES},
        primary=standard_segments(primary),
        primary_by_episode={ep:standard_segments([r for r in primary if r["episode"]==ep]) for ep in EPISODES},
        equal_anchors=standard_segments([r for r in primary if r["start"] in common]),
        all_complete_dense=standard_segments(all_rows),
        matched=matched_phases(all_rows),
        matched_by_episode={ep:matched_phases([r for r in all_rows if r["episode"]==ep]) for ep in EPISODES})
    pred=np.asarray([r["prediction"] for r in primary])
    output["primary_saturation"]=(np.abs(pred)>1).sum(axis=(0,1)).tolist()
    output["primary_after_command_clipping"]=standard_segments(
        [dict(r,prediction=np.clip(r["prediction"],-1,1).tolist()) for r in primary])
    write_json("summary.json",output,OUT)


if __name__=="__main__":
    main()
