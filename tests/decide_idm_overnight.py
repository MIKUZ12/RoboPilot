"""Apply the fixed physical and counterfactual gates to four held-out book starts."""

import argparse
import json
from pathlib import Path

import numpy as np

from idm_book_data import write_json


def read(path):
    return json.loads(path.read_text())


def physical_rows(run, reference, arm):
    rows=[]
    for demo in range(4):
        folder=run/"test"/arm
        live=read(folder/f"sim_{demo}_{arm}.json")
        native=read(folder/f"contact_{demo}_{arm}.json")
        expert=read(reference/"test/expert"/f"sim_{demo}_expert.json")
        empty=read(reference/"test/probe"/f"probe_{demo}.json")["physical_finger_widths_m"][1][-1]
        trace=live["physical_trace"]
        close=live["summary"]["first_physical_close"]
        ref_close=expert["summary"]["first_physical_close"]
        radius=np.linalg.norm(expert["physical_trace"][ref_close]["pad_midpoint_minus_book_m"])
        final_approach=max(np.linalg.norm(x["pad_midpoint_minus_book_m"]) for x in
                           expert["physical_trace"][max(0,ref_close-8):ref_close+1])
        distances=np.linalg.norm([r["pad_midpoint_minus_book_m"] for r in trace],axis=1)
        near=np.flatnonzero(distances<=radius)
        end=int(near[0]) if len(near) else min(ref_close,len(trace)-1)
        # Empty-close calibration is from the previous physical empty-air control.
        # Two millimetres is the existing physical narrowing resolution.
        gap=np.array([r["width_m"] for r in trace])
        empty_closed=gap<=empty+.002
        first_block=np.concatenate([np.asarray(c["actions"])[:,6] for c in live["chunks"]])[:16]
        bilateral=np.array([r["bilateral"] for r in native["per_control"]])
        any_finger=next((i for i,r in enumerate(native["per_control"]) if r.get("any_finger",bool(r["endpoint_finger_contacts"]))),None)
        lock_start=None
        if end>=2 and not bilateral[:end].any() and empty_closed[end-1]:
            last_open=np.flatnonzero(~empty_closed[:end])
            start=int(last_open[-1])+1 if len(last_open) else 0
            if end-start>=2 and distances[start]>radius:
                lock_start=start
        rows.append(dict(demo=demo,physical_close=close,expert_close=ref_close,early_empty_lock=lock_start,
                         near_reference_radius_cm=float(100*radius),first_near=int(near[0]) if len(near) else None,
                         final_eight_reference_radius_cm=float(100*final_approach),
                         entered_final_eight_approach=bool(distances.min()<=final_approach),first_finger_contact=any_finger,
                         min_distance_cm=float(100*distances.min()),width_at_approach_end_mm=float(1000*gap[end]),
                         sustained_command_at_zero=bool(np.all(first_block[:2]>0)),
                         initial_empty_lock=bool(np.all(first_block>0) and empty_closed[14:16].all() and
                                                 not bilateral[:16].any() and distances[15]>radius),
                         empty_reference_width_mm=float(1000*empty),
                         at_close_distance_cm=float(100*distances[close]) if close is not None else None,
                         first_command=float(live["chunks"][0]["actions"][0][6]),first_bilateral=native["first_bilateral"],
                         grasp=bool(native["grasped"] and live["summary"]["lifted"]),
                         collision=bool(native["collision"]),placed=bool(live["summary"]["task_success"]),
                         max_height_cm=float(100*live["summary"]["max_lift_m"])))
    return rows


def decision(run, reference, stage):
    folder=run/"test"
    rows16=physical_rows(run,reference,"B2-FT")
    immediate=any(r["physical_close"] is not None and r["physical_close"]<=2 for r in rows16)
    near_miss=any((not r["grasp"] or r["collision"]) and
                  (r["entered_final_eight_approach"] or r["first_finger_contact"] is not None or
                   r["first_bilateral"] is not None) for r in rows16)
    v4=stage in ("stride-v4","final-v4")
    need8=not immediate and near_miss and (not v4 or not any(r["sustained_command_at_zero"] for r in rows16))
    output=dict(need_eight=need8,any_step_two_closure=immediate,near_miss_or_collision=near_miss,physical={"16":rows16})
    if stage in ("stride","stride-v4"):
        write_json("stride_decision.json",output,folder)
        print("RUN_8" if need8 else "KEEP_16")
        return
    if need8:
        output["physical"]["8"]=physical_rows(run,reference,"B2-FT-8")
    translation=[read(folder/"probe-translation"/f"probe_{i}.json") for i in range(4)]
    gripper=[read(folder/"probe-gripper"/f"probe_{i}.json") for i in range(4)]
    motion_n=sum(r["follows_both_directions"] for r in translation)
    gripper_n=sum(r["follows_gripper_contrast"] for r in gripper)
    passing=[]
    for stride,rows in output["physical"].items():
        if sum(r["grasp"] for r in rows)>=3 and all(r["early_empty_lock"] is None and
                                                      (not v4 or not r["initial_empty_lock"]) for r in rows):
            passing.append((sum(r["grasp"] for r in rows),sum(r["placed"] for r in rows),
                            -sum(r["collision"] for r in rows),int(stride)))
    best_stride=max(passing)[-1] if passing else None
    passed=best_stride is not None and motion_n==4 and (v4 or gripper_n>=3)
    output.update(translation_following=motion_n,gripper_contrast=gripper_n,eligible_stride=best_stride,
                  passed_all=passed,disposition=("hard_stop" if stage in ("final-v3","final-v4") else ("A" if passed else "B")))
    if v4:
        output.update(c_recommendation="Go" if passed else "No-Go",gripper_probe_for_selection=False)
    write_json("decision.json",output,folder)
    print(output["disposition"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["stride","stride-v4","final-v2","final-v3","final-v4"])
    parser.add_argument("run",type=Path)
    parser.add_argument("reference",type=Path)
    args=parser.parse_args()
    decision(args.run,args.reference,args.stage)
