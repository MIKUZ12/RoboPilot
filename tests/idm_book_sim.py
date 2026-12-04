"""LIBERO playback, physical timing and contact instrumentation on recorded book episodes."""

import json
from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np
import robosuite
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.transform_utils import quat2axisangle

from idm_book_data import Demo, ROOT, TASK, VIEWS, first_close, write_json


ASSETS = ROOT / "code/LIBERO/libero/libero"


def local_model(xml):
    tree = ElementTree.fromstring(xml)
    for item in tree.findall("./asset/*[@file]"):
        old = item.get("file")
        if "/assets/" not in old:
            continue
        tail = old.rsplit("/assets/", 1)[1]
        base = Path(robosuite.__file__).parent / "models" if "/robosuite/" in old else ASSETS
        target = base / "assets" / tail
        if not target.exists():
            raise FileNotFoundError(target)
        item.set("file", str(target))
    return ElementTree.tostring(tree, encoding="unicode")


def make_env():
    env = OffScreenRenderEnv(bddl_file_name=str(ASSETS / "bddl_files/libero_10" / (TASK + ".bddl")),
                             camera_heights=128, camera_widths=128, control_freq=20, ignore_done=True)
    env.seed(173)
    env.reset()
    return env


def start_demo(env, demo):
    env.reset_from_xml_string(local_model(demo.xml))
    env.sim.reset()
    obs = env.set_init_state(demo.states[0])
    # LIBERO's exporter omits the first five control steps. MuJoCo qpos/qvel
    # do not contain the robosuite gripper's accumulated servo target.
    # These book demos start open. Rebuild that target without stepping physics.
    assert np.all(demo.actions[:5, -1] < 0)
    gripper = env.robots[0].gripper
    gripper.current_action = np.zeros(gripper.dof)
    substeps = round(env.env.control_timestep / env.env.model_timestep)
    for _ in range(5 * substeps):
        gripper.format_action(demo.actions[0, -1:])
    return obs


def state8(obs):
    rotation = quat2axisangle(np.array(obs["robot0_eef_quat"], copy=True))
    return np.concatenate([obs["robot0_eef_pos"], rotation, obs["robot0_gripper_qpos"]]).astype("float32")


def cameras(obs):
    return dict(zip(VIEWS, (obs["agentview_image"], obs["robot0_eye_in_hand_image"])))


def physical_offset():
    demo = Demo(4)
    j = first_close(demo.actions) - 1
    rows = []
    env = make_env()
    try:
        for delta in (0, 1):
            obs = start_demo(env, demo)
            for action in demo.actions[:j + 1]:
                obs, *_ = env.step(action)
            # Align integration state to recorded post-action frame, after warming controller state.
            obs = env.set_init_state(demo.states[j + 1])
            curr = state8(obs)
            camera_errors = {}
            for key, image in cameras(obs).items():
                recorded = demo.images[key][j].astype(float)
                camera_errors[key] = {mode: float(np.abs(view.astype(float)-recorded).mean())
                                      for mode, view in (("identity", image), ("vertical", image[::-1]),
                                                         ("horizontal", image[:, ::-1]), ("both", image[::-1, ::-1]))}
            obs, *_ = env.step(demo.actions[j + delta])
            nxt = state8(obs)
            clip = [nxt]
            for n in range(1, 6):
                obs, *_ = env.step(demo.actions[j + delta + n])
                clip.append(state8(obs))
            error = (np.stack(clip) - curr) - (demo.proprio[j+1:j+7] - demo.proprio[j])
            rows.append(dict(offset=delta, action=demo.actions[j + delta].tolist(),
                             before_position_error_m=float(np.linalg.norm(curr[:3]-demo.proprio[j,:3])),
                             before_finger_error_m=float(np.max(np.abs(curr[-2:]-demo.proprio[j,-2:]))),
                             after_position_error_m=float(np.linalg.norm(nxt[:3]-demo.proprio[j+1,:3])),
                             after_finger_error_m=float(np.max(np.abs(nxt[-2:]-demo.proprio[j+1,-2:]))),
                             six_step_relative_finger_mae_m=float(np.abs(error[:, -2:]).mean()),
                             six_step_relative_position_mae_m=float(np.abs(error[:, :3]).mean()),
                             current=curr.tolist(), actual_next=nxt.tolist(), target=demo.proprio[j+1].tolist(),
                             sim_raw_to_hdf5_image_mae=camera_errors))
    finally:
        env.close()
    result = dict(demo=4, observation_j=j, control_freq=demo.env_args["env_kwargs"]["control_freq"], branches=rows)
    write_json("physical_offset.json", result)
    print(json.dumps(result), flush=True)


class ContactTrace:
    def __init__(self, env):
        self.env = env
        model = env.sim.model
        self.model = model._model
        self.data = env.sim.data._data
        self.body_names = [model.body_id2name(int(i)) or "" for i in model.geom_bodyid]
        self.geom_names = [model.geom_id2name(i) or "" for i in range(model.ngeom)]
        finger_geoms = env.robots[0].gripper.important_geoms
        self.pad_side = {model.geom_name2id(name): side for side in ("left", "right")
                         for name in finger_geoms[side + "_fingerpad"]}
        self.book_geoms = {model.geom_name2id(name) for name in env.env.objects_dict["black_book_1"].contact_geoms}
        self.book_id = env.env.obj_body_id["black_book_1"]
        self.start_z = float(self.data.xpos[self.book_id, 2])
        self.rows = []

    def measure_contacts(self):
        fingers = set()
        table = False
        peak = 0.0
        pair = None
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            ids = (int(contact.geom1), int(contact.geom2))
            names = [self.body_names[g] + "/" + self.geom_names[g] for g in ids]
            for pad, obj in (ids, ids[::-1]):
                if pad in self.pad_side and obj in self.book_geoms:
                    fingers.add(self.pad_side[pad])
            for robot, other in (names, names[::-1]):
                if "black_book" in robot and ("table" in other or "arena" in other):
                    table = True
                hand = "gripper0" in robot
                arm = "robot0_link" in robot and "robot0_link0" not in robot
                obstacle = any(name in other for name in ("table", "desk_caddy", "mug", "floor"))
                if (hand or arm) and obstacle:
                    force = np.empty(6, dtype=np.float64)
                    mujoco.mj_contactForce(self.model, self.data, i, force)
                    if force[0] > peak:
                        peak, pair = float(force[0]), [robot, other]
        return dict(lift_m=float(self.data.xpos[self.book_id, 2]-self.start_z),
                    table_contact=table, finger_contacts=sorted(fingers), peak_obstacle_n=peak, peak_pair=pair)

    def record(self, state, reward, success):
        pad_center = np.mean([self.data.geom_xpos[g] for g in self.pad_side],axis=0)
        self.rows.append(dict(width_m=float(abs(state[-2]-state[-1])), reward=float(reward),
                              pad_midpoint_minus_book_m=(pad_center-self.data.xpos[self.book_id]).tolist(),
                              task_success=bool(success), **self.measure_contacts()))

    def summary(self, initial_width):
        peak_width = initial_width
        close = None
        narrowing = 0
        lifted = grabbed = False
        span = []
        for i, row in enumerate(self.rows):
            peak_width = max(peak_width, row["width_m"])
            narrowing = narrowing + 1 if peak_width - row["width_m"] >= .002 else 0
            if narrowing == 2 and close is None:
                close = i - 1
            if row["lift_m"] >= .02 and not row["table_contact"]:
                span.append(row)
                if len(span) >= 3:
                    lifted = True
                    grabbed = grabbed or any(len(r["finger_contacts"]) == 2 for r in span)
            else:
                span = []
        maximum = max(self.rows, key=lambda x: x["peak_obstacle_n"])
        return dict(first_physical_close=close, lifted=lifted, grasped=grabbed,
                    max_lift_m=max(r["lift_m"] for r in self.rows), peak_obstacle_n=maximum["peak_obstacle_n"],
                    collision=maximum["peak_obstacle_n"] >= 5, peak_pair=maximum["peak_pair"],
                    task_success=any(r["task_success"] for r in self.rows))


if __name__ == "__main__":
    physical_offset()
