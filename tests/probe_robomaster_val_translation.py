"""Compare one v2 action block under generated and expert external video for Val 14."""
import argparse
import json
import time

import numpy as np
from PIL import Image
import torch

from eval_asymmetric_idm import TrainedBookPolicy
from idm_book_data import Demo, HORIZON, ROOT, SEED, VIEWS, write_json


BASE = ROOT / "experiments/idm-asymmetric-r1"
OUT = BASE / "val_geometry_generation/direction"
RM = OUT.parent / "robomaster"


def compare(query, reference):
    q, r = query[:, :3].sum(axis=0), reference[:, :3].sum(axis=0)
    scale = np.linalg.norm(q) * np.linalg.norm(r)
    return dict(query_net_xyz=q.tolist(), reference_net_xyz=r.tolist(),
                direction_cosine=float(np.dot(q, r) / scale) if scale else None,
                axis_net_ratio=[float(a / b) if abs(b) > 1e-8 else None for a,b in zip(q,r)],
                projected_length_ratio=float(np.dot(q,r) / np.dot(r,r)) if np.dot(r,r) else None)


def sample_future(rgb, controls_per_frame, current_upright):
    if rgb.ndim != 4 or rgb.shape[0] != 37 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected 37 clean uint8 RGB frames in display orientation")
    if not np.isfinite(controls_per_frame) or controls_per_frame <= 0:
        raise ValueError("The fixed speed factor must be positive")
    pos = np.arange(1,HORIZON+1,dtype=float) / controls_per_frame
    if pos[-1] > len(rgb)-1:
        raise ValueError("Requested control window extends past the generated clip")
    lo = np.floor(pos).astype(int)
    hi = np.ceil(pos).astype(int)
    height,width=current_upright.shape[:2]
    used = {i:np.asarray(Image.fromarray(rgb[i]).resize((width,height),Image.Resampling.BILINEAR),
                         dtype=np.float32) for i in set(lo)|set(hi)}
    used[0]=np.asarray(current_upright,dtype=np.float32)
    # The policy prepends the real renderer frame; k=1..16 are the only generated observations.
    future = np.stack([np.rint((1-(s-l))*used[l] + (s-l)*used[h]).astype(np.uint8)
                       for s,l,h in zip(pos,lo,hi)])
    return future, pos.tolist()


@torch.inference_mode()
def main(wait_for_calibration):
    allowed=json.loads((BASE/"zero_diagnosis/panel/independent_val.json").read_text())["windows"]
    assert (9,14,0) in {(w["task"],w["episode"],w["start"]) for w in allowed}
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    policy=TrainedBookPolicy(BASE/"ft_v2/action_expert_step_1100.pt")
    assert policy.step==1100
    demo=Demo(14)
    now=demo.current(0)
    future=demo.future_views(0)
    wrist=np.repeat(now[VIEWS[1]][None],HORIZON,axis=0)
    state=demo.proprio[0]
    def predict(raw_external):
        lat=policy.encode(now,{VIEWS[0]:raw_external,VIEWS[1]:wrist})
        return policy.infer(lat,state,"B2-FT",0).astype(np.float64)
    expert_video=predict(future[VIEWS[0]])
    expert_action=demo.actions[1:1+HORIZON].astype(np.float64)
    reference=dict(task=9,split="val",demo=14,step=1100,seed=SEED,chunk=0,
                   expert_video_vs_expert_action=compare(expert_video,expert_action),
                   expert_video_actions=expert_video.tolist(),expert_actions=expert_action.tolist())
    write_json("expert.json",reference,OUT)
    print("Expert future complete",reference["expert_video_vs_expert_action"],flush=True)
    plan=OUT/"speed_plan.json"
    if wait_for_calibration:
        while not plan.exists():
            time.sleep(2)
    config=json.loads(plan.read_text())
    rgb=np.load(RM/"clean_rgb.npy",allow_pickle=False,mmap_mode="r")
    results=[]
    for row in config["mappings"]:
        external,positions=sample_future(rgb,row["controls_per_frame"],now[VIEWS[0]][::-1])
        # Official generation is upright. The shared normal entry point expects raw renderer rows.
        pred=predict(np.ascontiguousarray(external[:,::-1]))
        results.append(dict(mapping=row,source_frame_positions=positions,
            generated_vs_expert_video=compare(pred,expert_video),
            generated_vs_expert_action=compare(pred,expert_action),generated_actions=pred.tolist()))
    write_json("probe.json",dict(**reference,mappings=results,current_external="real obs[0]",
        wrist="identical current wrist; future repeated and masked from layer 1",
        future_resize="entire clean frame to 128x128; bilinear spatial and linear temporal interpolation",
        source=str(RM/"clean_rgb.npy")),OUT)
    print("Generated future complete",[(row["mapping"],row["generated_vs_expert_video"]) for row in results],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--wait-for-calibration",action="store_true")
    main(ap.parse_args().wait_for_calibration)
