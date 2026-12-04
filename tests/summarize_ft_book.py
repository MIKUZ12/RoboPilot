"""Collect per-initial-state scores from the unchanged paired and 500 Hz protocols."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def summarize(run, reference_run=None):
    path=run/"test"
    arms=["expert","A","B2","B2-FT"]
    if (path/"B2-FT-8"/"contact_3_B2-FT-8.json").exists():
        arms.append("B2-FT-8")
    rows=[]
    for arm in arms:
        folder=(reference_run/"test"/arm if reference_run and arm in ("expert","A","B2") else path/arm)
        for demo in range(4):
            sim=read(folder/f"sim_{demo}_{arm}.json")
            native=read(folder/f"contact_{demo}_{arm}.json")
            offline=read(folder/f"offline_{demo}.json")[arm] if arm!="expert" else {}
            assert native["native_dt"]==.002 and native["total_native_ticks"]==25*sim["steps"]
            assert max(native[k] for k in ("max_state_difference","max_width_difference_m","max_height_difference_m"))<=1e-5
            s=sim["summary"]
            close=s["first_physical_close"]
            delta=sim["physical_trace"][close]["pad_midpoint_minus_book_m"] if close is not None else None
            rows.append(dict(arm=arm,demo=demo,approach_cosine=offline.get("approach_cosine"),
                approach_z_mae=offline.get("approach_z_mae"),expert_first_close_instruction=offline.get("close_reference"),
                predicted_first_close_instruction=offline.get("close_predicted"),signed_close_offset=offline.get("close_error"),
                physical_close_step=s["first_physical_close"],first_bilateral_step=native["first_bilateral"],
                close_pad_book_distance_cm=None if delta is None else float(100*np.linalg.norm(delta)),
                close_pad_minus_book_z_cm=None if delta is None else float(100*delta[2]),
                off_table=s["lifted"],grasp=native["grasped"],max_height_cm=100*s["max_lift_m"],
                collision=native["collision"],peak_obstacle_n=native["peak_obstacle_n"],peak_collision_pair=native["peak_pair"],
                placed=s["task_success"],native_ticks=native["total_native_ticks"],
                max_replay_state_difference=native["max_state_difference"]))
            if offline:
                k=offline["close_reference"]
                with np.load(folder/f"offline_actions_{demo}.npz",allow_pickle=False) as parts:
                    err=np.abs(parts[arm]-parts["truth"])
                for phase,window in (("pre_close",slice(0,k-4)),("close",slice(k-4,k+5)),
                                     ("post_close",slice(k+5,k+21))):
                    rows[-1][phase+"_z_mae"]=float(err[window,2].mean())
                    rows[-1][phase+"_gripper_mae"]=float(err[window,6].mean())
    with (path/"paired.csv").open("w",newline="") as out:
        wr=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        wr.writeheader()
        wr.writerows(rows)
    report={}
    for arm in arms:
        rs=[r for r in rows if r["arm"]==arm]
        out=dict(n=len(rs),grasp=sum(r["grasp"] for r in rs),off_table=sum(r["off_table"] for r in rs),
                 collision=sum(r["collision"] for r in rs),placed=sum(r["placed"] for r in rs),
                 physical_close_steps=[r["physical_close_step"] for r in rs],
                 first_bilateral_steps=[r["first_bilateral_step"] for r in rs],
                 peak_heights_cm=[r["max_height_cm"] for r in rs],native_ticks=sum(r["native_ticks"] for r in rs))
        if arm!="expert":
            offsets=[r["signed_close_offset"] for r in rs if r["signed_close_offset"] is not None]
            out.update(approach_cosine=float(np.mean([r["approach_cosine"] for r in rs])),
                       approach_z_mae=float(np.mean([r["approach_z_mae"] for r in rs])),
                       close_offsets=[r["signed_close_offset"] for r in rs],
                       mean_offset=float(np.mean(offsets)) if offsets else None,close_events=len(offsets))
        report[arm]=out
    (path/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    motion_dir=path/"probe-translation" if (path/"probe-translation"/"probe_3.json").is_file() else path/"probe"
    probes=[read(motion_dir/f"probe_{i}.json") for i in range(4)]
    following=dict(n=len(probes),directions_both=sum(r["follows_both_directions"] for r in probes),
                   arm_direction_cosines=[r["predicted_direction_cosine"] for r in probes],
                   reference_first_close=[r["reference_first_close"] for r in probes],
                   predicted_first_close=[r["predicted_first_close"] for r in probes],
                   final_widths_mm=[[1000*v[-1] for v in r["physical_finger_widths_m"]] for r in probes])
    if motion_dir.name=="probe-translation":
        following.update(keeps_grippers_open_both=sum(r["keeps_both_grippers_open"] for r in probes),
                         own_direction_cosines=[[r["predicted_versus_measured_cosines"][i][i]
                                                 for i in (0,1)] for r in probes],
                         untouched_nontranslation_max_difference=max(r["nontranslation_command_max_difference"] for r in probes))
    else:
        following["gripper_transition"]=sum(r["follows_gripper_transition"] for r in probes)
    (motion_dir/"summary.json").write_text(json.dumps(following,indent=2,allow_nan=False)+"\n")
    gripper_path=path/"probe-gripper"
    if (gripper_path/"probe_3.json").exists():
        grip=[read(gripper_path/f"probe_{i}.json") for i in range(4)]
        paired=dict(n=len(grip),gripper_transition=sum(r["follows_gripper_transition"] for r in grip),
                    gripper_contrast=sum(r["follows_gripper_contrast"] for r in grip),
                    predicted_first_close=[r["predicted_first_close"] for r in grip],
                    gripper_means_after_transition=[r["gripper_mean_steps_4_to_15"] for r in grip],
                    reference_first_close=[r["reference_first_close"] for r in grip],
                    closure_offsets=[r["closure_offset"] for r in grip],
                    max_arm_command_diff=max(r["arm_command_max_difference"] for r in grip),
                    max_simulated_endpoint_difference_mm=max(r["simulated_endpoint_difference_mm"] for r in grip),
                    max_matched_render_path_difference_mm=max(r["matched_render_max_path_difference_mm"] for r in grip),
                    raw_physical_max_path_differences_mm=[r["unmatched_physics_max_path_difference_mm"] for r in grip],
                    external_pixel_mae=[r["external_video_mae"] for r in grip],
                    external_latent_max_difference=[r["latent_future_external_max_difference"] for r in grip],
                    current_latent_max_difference=max(r["latent_current_max_difference"] for r in grip),
                    masked_wrist_latent_max_difference=max(r["latent_future_wrist_max_difference"] for r in grip),
                    gripper_mae_open_close=np.mean([r["gripper_mae_each"] for r in grip],axis=0).tolist())
        (gripper_path/"summary.json").write_text(json.dumps(paired,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("run",type=Path)
    ap.add_argument("--reference-run",type=Path)
    args=ap.parse_args()
    summarize(args.run,args.reference_run)
