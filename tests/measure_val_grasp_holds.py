"""Measure off-table carry and bilateral contact spans in stored Val handoffs."""
import json
from itertools import groupby
from math import hypot
from pathlib import Path


BASE = Path(__file__).resolve().parents[2] / "experiments/idm-asymmetric-r1"
REFERENCE = BASE / "val_causal_v2/handoff"
OUT = BASE / "val_spatial_drift_v2"


def spans(flags):
    """Inclusive control-step intervals, preserving the original 20 Hz clock."""
    return [[items[0][0], items[-1][0]] for flag, group in groupby(enumerate(flags), key=lambda x: x[1])
            if flag and (items := list(group))]


def measured(directory, demo, arm):
    sim = json.loads((directory / f"sim_{demo}_{arm}.json").read_text())
    contact = json.loads((directory / f"contact_{demo}_{arm}.json").read_text())
    measured = json.loads((directory / f"result_{demo}.json").read_text())
    measured = measured.get("model", measured)
    trace, physics = sim["physical_trace"], contact["per_control"]
    assert len(trace) == len(physics) == sim["steps"] and all(s["ticks"] == 25 for s in physics)
    assert measured["live_replay_max_state_error"] < 1e-5
    airborne = [r["lift_m"] >= .02 and not r["table_contact"] for r in trace]
    height = [float(r["lift_m"]) * 100 for r in trace]
    gripper = [a[6] for c in sim["chunks"] for a in c["actions"]][:sim["steps"]]
    assert len(gripper) == sim["steps"]
    intervals = []
    for start, end in spans(airborne):
        contact_steps = [i for i in range(start, end+1) if physics[i]["lifted_bilateral"]]
        if not contact_steps:
            continue
        first_grasp = contact_steps[0]
        reopen = next((i for i in range(first_grasp,len(gripper)-1)
                       if gripper[i] < 0 and gripper[i+1] < 0),None)
        intervals.append(dict(start=start, end=end, controls=end-start+1,
            first_bilateral_control=contact_steps[0], last_bilateral_control=contact_steps[-1],
            bilateral_control_count=len(contact_steps), max_height_cm=max(height[start:end+1]),
            first_sustained_open_command_after_contact=reopen,
            last_airborne_bilateral_minus_open=None if reopen is None else contact_steps[-1]-reopen,
            airborne_end_minus_open=None if reopen is None else end-reopen,
            final_height_in_span_cm=height[end], later_below_two_cm=any(x < 2 for x in height[end+1:]),
            later_table_contact=any(x["table_contact"] for x in trace[end+1:])))
    held = [a and b["lifted_bilateral"] for a,b in zip(airborne,physics,strict=True)]
    assert measured["grasp"] == any(interval["controls"] >= 3 for interval in intervals)
    if directory == OUT/"stride_4" and intervals:
        positions = json.loads((OUT/"timeline"/f"stride_4_demo_{demo}.json").read_text())
        book = positions["book_world_m"]
        assert positions["first_obs_index"] == 0 and len(book) == len(trace)+1
        for interval in intervals:
            a = interval["first_bilateral_control"]+1
            b = interval["last_bilateral_control"]+1
            interval["peak_horizontal_book_travel_between_airborne_bilateral_contacts_cm"] = max(
                100*hypot(book[i][0]-book[a][0],book[i][1]-book[a][1]) for i in range(a,b+1))
    return dict(**measured, first_bilateral_substep_control=contact["first_bilateral"],
                bilateral_in_air_spans_20hz=spans(held), carry_episodes=intervals,
                longest_bilateral_in_air_controls=max((b-a+1 for a,b in spans(held)),default=0),
                final_height_cm=height[-1], final_table_contact=trace[-1]["table_contact"],
                final_finger_contacts=trace[-1]["finger_contacts"], first_max_height_step=height.index(max(height)))


def main():
    rows = {}
    for name, directory, arm in [("expert",REFERENCE/"expert","expert"),
                                  ("16",REFERENCE/"stride_16","v2"),
                                  ("8",REFERENCE/"stride_8","v2"),("4",OUT/"stride_4","v2")]:
        rows[name] = {e:measured(directory,e,arm) for e in (14,22,43)}
    out = dict(seed=173, model_step=1100, observations_before_handoff=3,
        definitions=["Table-free height >=2 cm at end of a 20 Hz control; all intervals inclusive.",
                     "Bilateral-in-air marks at least one simultaneous two-pad contact and >=2 cm with no table contact in a native 500 Hz tick of that control. Consecutive controls need not have uninterrupted contact at every native tick.",
                     "Carry episode requires table-free altitude at each control and at least one bilateral-in-air tick. The standard grasp metric requires at least three consecutive airborne controls."],rows=rows)
    path=OUT/"holds.json"
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)
    for stride,cases in rows.items():
        print(stride,[(d,r["grasp"],r["longest_bilateral_in_air_controls"],round(r["max_height_cm"],2),
                       round(r["final_height_cm"],2),r["placed"]) for d,r in cases.items()])


if __name__=="__main__":
    main()
