"""Audit book placement from saved controls and the real LIBERO goal predicate."""

import argparse
import csv
from pathlib import Path
import shutil
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from diagnose_b1_place import SITE, initialize, read
from idm_book_data import Demo, ROOT, TASK, write_json
from idm_book_sim import ASSETS, ContactTrace, state8
from libero.libero.envs.env_wrapper import ControlEnv
from report_mlp265_grasp import projection
from vta_val_reference import VAL, check_val


SOURCE = ROOT / "experiments/b1-stage2-7woDs2Ez"
REFERENCE = ROOT / "experiments/b1-placement-MEDRchx6"


def make_replay_env():
    env = ControlEnv(bddl_file_name=str(ASSETS/"bddl_files/libero_10"/(TASK+".bddl")),
                     use_camera_obs=False, has_offscreen_renderer=False, control_freq=20, ignore_done=True)
    env.seed(173)
    env.reset()
    return env


def quat(q):
    return Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]])


def orientation(q, reference):
    current, expert = quat(q), quat(reference)
    upright = current.apply([0, 0, 1]) @ expert.apply([0, 0, 1])
    return dict(tilt_deg=float(np.rad2deg(np.arccos(np.clip(upright,-1,1)))),
                rotation_deg=float(np.rad2deg((expert.inv()*current).magnitude())))


def teacher_stage(expert_rows, t):
    close = next(r["t"] for r in expert_rows if r["action"][-1] > 0)
    lift = next(r["t"] for r in expert_rows if r["lifted_bilateral"])
    inside = next(r["t"] for r in expert_rows if r["success"])
    near = next(r["t"] for r in expert_rows if r["t"] >= lift and np.linalg.norm(r["book_delta"][:2]) < .08)
    if t < close:
        return "approach"
    if t < lift:
        return "close_and_lift"
    if t < near:
        return "carry"
    if t < inside:
        return "slot_approach_and_insert"
    return "in_slot_tail"


def inspect_clock(demo, rows, teacher, camera, t):
    ee = np.asarray(rows[t-1]["eef"])
    ref = demo.proprio[:,:3]
    distances = np.linalg.norm(ref-ee,axis=1)
    match = int(np.argmin(distances))
    original = min(t,demo.length-1)
    j = ((t-1)//16)*16
    idx = np.minimum(j+np.arange(17),demo.length-1)
    uv = projection(ref[idx], *camera)
    return dict(control=t, live_eef_cm=(100*ee).tolist(),
                fixed_same_t=original, fixed_eef_cm=(100*ref[original]).tolist(),
                delta_eef_cm=(100*(ee-ref[original])).tolist(),
                nearest_expert=match, nearest_error_cm=float(100*distances[match]),
                phase_lead_steps=match-original, lead_vs_elapsed=match-t,
                nearest_expert_stage=teacher_stage(teacher,match),
                planner_block=j, fixed_window_indices=idx.tolist(),
                fixed_window_stages=list(dict.fromkeys(teacher_stage(teacher,i) for i in idx)),
                capped_frames=int((j+np.arange(17)>=demo.length).sum()),
                stationary_last=bool(idx[0]==idx[-1]),
                fixed_window_eef_delta_cm=(100*(ref[idx[-1]]-ref[idx[0]])).tolist(),
                fixed_window_uv=uv.tolist())


def replay(demo, folder, teacher_rows):
    saved = read(folder/"trajectory.json")
    rows = saved["controls"]
    terminal_expert = next(r for r in teacher_rows if r["success"])
    env = make_replay_env()
    try:
        obs = initialize(env,demo)
        trace = ContactTrace(env)
        region_state = env.env.object_states_dict[SITE]
        book_state = env.env.object_states_dict["black_book_1"]
        region = env.env.object_sites_dict[SITE]
        point_name = f"{type(region_state).__name__}.{type(region).__name__}"
        assert point_name in ("SiteObjectState.SiteObject","SiteObjectState.TargetZone")
        assert env.env.parsed_problem["goal_state"] == [("in","black_book_1",SITE)] or [
            list(r) for r in env.env.parsed_problem["goal_state"]] == [["in","black_book_1",SITE]]
        book_geom, = trace.book_geoms
        assert trace.model.geom_type[book_geom] == mujoco.mjtGeom.mjGEOM_BOX
        cam = env.sim.model.camera_name2id("agentview")
        camera = (trace.data.cam_xpos[cam].copy(),
                  trace.data.cam_xmat[cam].reshape(3,3).copy()*[1,-1,-1],
                  64/np.tan(np.deg2rad(trace.model.cam_fovy[cam])/2))
        deltas = []
        error = np.zeros(3)
        for t, row in enumerate(rows,1):
            assert row["t"] == t
            obs, *_ = env.step(np.clip(row["action"],-1,1))
            state = state8(obs)
            body = trace.data.xpos[trace.book_id]
            error = np.maximum(error, [abs(state[:3]-row["eef"]).max(),
                                       abs(body-row["book"]).max(),
                                       abs(abs(float(state[-2]-state[-1]))-row["width_m"])])
            center = env.sim.data.get_site_xpos(SITE)
            mat = env.sim.data.get_site_xmat(SITE)
            half = np.abs(mat @ region.size)
            upper, lower = half, -half-np.array([0,0,.01])
            difference = body-center
            margin = np.minimum(difference-lower,upper-difference)
            axes_ok = margin>0
            contained = bool(region_state.check_contain(book_state))
            contact = bool(region_state.check_contact(book_state))
            success = bool(env.check_success())
            assert contained == bool(axes_ok.all()) and success == (contact and contained) == row["success"]
            center_delta = trace.data.geom_xpos[book_geom]-center
            assert (trace.measure_contacts()["finger_contacts"] == row["fingertips"])
            deltas.append(dict(t=t, body_delta_cm=(100*difference).tolist(),
                               center_delta_cm=(100*center_delta).tolist(),
                               xy_cm=float(100*np.linalg.norm(difference[:2])),
                               center_xy_cm=float(100*np.linalg.norm(center_delta[:2])),
                               margin_cm=(100*margin).tolist(), axes_ok=axes_ok.tolist(),
                               allowed_cm=[(100*lower).tolist(),(100*upper).tolist()],
                               contact_predicate=contact, contain_predicate=contained, success=success,
                               width_mm=1000*row["width_m"], both_fingers=bool(row["bilateral"]),
                               end_fingers=row["fingertips"], closed_command=row["action"][-1]>0,
                               grip_command=row["action"][-1], collision_n=row["peak_n"],
                               **orientation(row["book_quat"],terminal_expert["book_quat"])))
        assert error.max()<1e-5, (demo.number,error)
        closest = min(deltas,key=lambda r:r["xy_cm"])
        nearest_center = min(deltas,key=lambda r:r["center_xy_cm"])
        in_xy = [r for r in deltas if all(r["axes_ok"][:2])]
        fit_z_in_xy = max(in_xy,key=lambda r:r["margin_cm"][2],default=None)
        return dict(demo=demo.number,source=str(folder),predicate_class=point_name,
                    expert_placed_pose_at=terminal_expert["t"], min_xy=closest,
                    min_center_xy=nearest_center, best_z_while_xy_in=fit_z_in_xy,
                    xy_in_steps=len(in_xy), xy_in_open_commands=sum(r["grip_command"]<0 for r in in_xy),
                    xy_in_open_no_contact=sum(r["grip_command"]<0 and not r["end_fingers"] for r in in_xy),
                    first_open_near=min((r["t"] for r in in_xy if r["grip_command"]<0),default=None),
                    first_in=min((r["t"] for r in deltas if r["success"]),default=None),
                    log_replay_max_error=error.tolist(),
                    clocks=[inspect_clock(demo,rows,teacher_rows,camera,t) for t in (56,closest["t"]) if t<=len(rows)],
                    timeline=deltas)
    finally:
        env.close()


def best_from_log(folder):
    data = read(folder/"trajectory.json")
    rows = data["controls"]
    m = read(folder/"metrics.json")
    r = min(rows,key=lambda row:np.linalg.norm(row["book_delta"][:2]))
    return dict(demo=m["demo"],step=m["checkpoint"],grasp=m["grasp"],place=m["place"],
                collision=m["collision"],peak_n=m["peak_force_n"],steps=m["steps"],
                height_cm=m["peak_height_cm"],min_xy_cm=m["book_min_xy_cm"],min_xy_t=r["t"],
                z_at_min_xy_cm=100*r["book_delta"][2],
                first_bilateral_lift=m["summary"]["first_lift_bilateral"],
                median_vta_a_seconds=m["median_vta_a_seconds"], seconds=m["seconds"])


def slot_contacts(root):
    episode = 22
    check_val(episode)
    demo = Demo(episode)
    folder = SOURCE/f"closed/0400/cfg1/demo{episode}"
    rows = read(folder/"trajectory.json")["controls"]
    env = make_replay_env()
    try:
        obs = initialize(env,demo)
        trace = ContactTrace(env)
        controller = env.robots[0].controller
        physics_step = env.sim.step
        relevant = []
        ticks = []
        contact_force = np.empty(6)

        def sample_contacts():
            result = physics_step()
            obstacles = []
            for i in range(trace.data.ncon):
                contact = trace.data.contact[i]
                a,b = int(contact.geom1),int(contact.geom2)
                if a not in trace.book_geoms and b not in trace.book_geoms:
                    continue
                other = b if a in trace.book_geoms else a
                mujoco.mj_contactForce(trace.model,trace.data,i,contact_force)
                obstacles.append((trace.body_names[other],trace.geom_names[other],float(contact_force[0])))
            ticks.append(obstacles)
            return result

        for row in rows[:192]:
            action = np.asarray(row["action"])
            start = state8(obs)
            if row["t"]>176:
                ticks.clear()
                with patch.object(env.sim,"step",sample_contacts):
                    obs,*_ = env.step(action)
            else:
                obs,*_ = env.step(action)
            assert np.max(np.abs(state8(obs)[:3]-row["eef"]))<1e-5
            if row["t"]<=176:
                continue
            assert len(ticks)==25
            forces = {}
            counts = {}
            for contacts in ticks:
                for body,geom,force in contacts:
                    name = f"{body}/{geom}"
                    forces[name] = max(force,forces.get(name,0.))
                for name in {f"{body}/{geom}" for body,geom,_ in contacts}:
                    counts[name] = counts.get(name,0)+1
            relevant.append(dict(t=row["t"],command=action.tolist(),
                                 controller_goal_xyz_cm=(100*controller.goal_pos).tolist(),
                                 goal_minus_start_cm=(100*(controller.goal_pos-start[:3])).tolist(),
                                 actual_delta_cm=(100*(state8(obs)[:3]-start[:3])).tolist(),
                                 book_contact_peaks_n=forces,book_contact_tick_counts=counts))
    finally:
        env.close()
    write_json("demo22_slot_contact_500hz.json",relevant,root)


def audits(root):
    for episode in VAL:
        check_val(episode)
        demo = Demo(episode)
        teacher = read(REFERENCE/f"demo{episode}/expert.json")["rows"]
        fixed = SOURCE/f"closed/0400/cfg1/demo{episode}"
        audit = replay(demo,fixed,teacher)
        write_json(f"audit_demo{episode}.json",audit,root)
        print("AUDIT",episode,audit["min_xy"],"inside XY",audit["xy_in_steps"],flush=True)
    # The original run already saved the exact block containing t=188.
    panel = SOURCE/"closed/0400/cfg1/demo22/carry_or_approach_t176"
    for suffix in (".jpg",".json",".npz"):
        shutil.copy2(panel.with_suffix(suffix),root/f"demo22_slot_t176{suffix}")


def finish(root):
    results = []
    for episode in VAL:
        check_val(episode)
        for step in (200,400,800):
            results.append(dict(route="fixed",**best_from_log(SOURCE/f"closed/{step:04d}/cfg1/demo{episode}")))
        results.append(dict(route="fixed",**best_from_log(root/f"fixed/closed/0600/cfg1/demo{episode}")))
        path = root/f"phase/closed/0400/cfg1/demo{episode}"
        phase = read(path/"phase.json")
        demo = Demo(episode)
        anchors = np.asarray([b["expert_anchor"] for b in phase["chunks"]])
        assert anchors[0] <= 48 and (np.diff(anchors)>=0).all() and (np.diff(anchors)<=48).all()
        assert np.max(anchors) < demo.length
        results.append(dict(route="phase",**best_from_log(path)))
        teacher = read(REFERENCE/f"demo{episode}/expert.json")["rows"]
        audit = replay(demo,path,teacher)
        write_json(f"phase_predicate_demo{episode}.json",audit,root)
    with (root/"paired.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(sorted(results,key=lambda r:(r["route"],r["step"],r["demo"])))
    for route,step in (("fixed",200),("fixed",400),("fixed",600),("fixed",800),("phase",400)):
        runs = [r for r in results if r["route"]==route and r["step"]==step]
        assert len(runs)==3
        print(route,step,"grasp/place",sum(r["grasp"] for r in runs),sum(r["place"] for r in runs),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("stage",choices=("audit","contact","finish"))
    args = parser.parse_args()
    {"audit":audits,"contact":slot_contacts,"finish":finish}[args.stage](args.root)
