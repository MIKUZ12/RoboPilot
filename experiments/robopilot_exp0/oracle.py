"""RoboDojo-only Oracle initial states and independent local skill scoring."""
import importlib
from functools import wraps
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from benchmarks.utils.action_conversion import (
    eef20d_to_robodojo_link6_16d,
    robodojo_link6_to_eef20d,
)

WORLD_TO_CANONICAL = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
FINGER_CENTER = np.array([.145, 0., 0.])
OBJECTS = ("drawer", "garage", "mouse")
DRAWER_TEXT = "Open the drawer of the white cabinet on the left."
REPLAY_VARIANTS = {"replay_baseline": "baseline", "replay_repeat": "repeat",
                   "replay_kv": "kv_030", "replay_sfmi": "sfmi"}
CASES = {
    **{mode: ("drawer", 0, DRAWER_TEXT) for mode in REPLAY_VARIANTS},
    "drawer_far_usd": ("drawer", 0, DRAWER_TEXT),
    "drawer_near_usd": ("drawer", 0, DRAWER_TEXT),
    "drawer_far": ("drawer", 0, "Open the drawer of the white cabinet on the left."),
    "drawer_near": ("drawer", 0, "Open the drawer of the white cabinet on the left."),
    "garage_pick": ("garage", 0, "Pick up the green figurine with the left gripper and lift it above the table."),
    "mouse_pick": ("mouse", 1, "Pick up the mouse with the right gripper and lift it above the table."),
    "garage_hold": ("garage", 0, "Keep holding the green figurine and lift it straight up."),
    "garage_release": ("garage", 0, "Lower the green figurine onto the table, release it, and move the left gripper away."),
}


def rotation(q):
    return Rotation.from_quat(np.roll(q, -1))


def make_ref(record_path, frame, arm):
    chunk = json.loads((record_path / f"chunk_{frame // 32:04d}_wam.json").read_text())
    k = frame % 32
    joints = np.column_stack((chunk["observed_tcp_poses"]["samples"][k],
                              chunk["observed_gripper_states"]["samples"][k])).reshape(-1)
    xyz = joints[arm*10:arm*10+3] @ WORLD_TO_CANONICAL
    q = eef20d_to_robodojo_link6_16d(joints)[arm*8+3:arm*8+7]
    return xyz, q


class OracleTrial:
    def __init__(self, env, mode, path, source):
        self.env = env
        self.mode = mode
        self.path = path
        self.source = source
        self.label, self.arm_idx, self.instruction = CASES[mode]
        self.manager = env.robot_manager
        self.robots = [r for r in self.manager.robot_list if r.type == "target"]
        assert len(self.robots) == 2 and "left" in self.robots[0].arm_name
        self.robot = self.robots[self.arm_idx]
        self.art = self.manager.robot_key[self.manager.robot_list.index(self.robot)]
        self.ids = torch.tensor([0], device=self.art.device, dtype=torch.long)
        self.prior = self.observe()
        self.reference = None
        self.robust_grasp = None
        self.setup = {}
        self.steps = []

    def observe(self):
        poses = [self.manager.get_real_endpose(r, [0])[0] for r in self.robots]
        tcp = robodojo_link6_to_eef20d(*poses, 1., 1.).reshape(2, 10)[:, :3] @ WORLD_TO_CANONICAL
        pos = {label: np.asarray(self.env.reward_manager.func_parser.get_label_pose(label)[0][0], dtype=float)
               for label in OBJECTS}
        angles = self.art.data.joint_pos[0, self.robot.gripper_joint_indices].detach().cpu().numpy()
        r = self.robot.gripper_scale
        g = float((angles[0] - r[0]) / (r[1] - r[0]))
        if self.robot.gripper_move["sign"] == -1:
            g = 1 - g
        return {"tcp": tcp, "poses": np.array(poses), "open": g, "positions": pos}

    def step(self, count, *, render=False):
        for i in range(count):
            self.env.sim_step(render=render and i == count - 1)

    def set_gripper(self, opening):
        r = self.robot
        amount = opening if r.gripper_move["sign"] == 1 else 1-opening
        value = r.gripper_scale[0] + amount*(r.gripper_scale[1]-r.gripper_scale[0])
        _, multiplier, offset = r.gripper_move["mimic"]
        desired = torch.tensor([[value, value*multiplier+offset]], device=self.art.device, dtype=torch.float32)
        self.art.set_joint_position_target(desired, joint_ids=r.gripper_joint_indices, env_ids=self.ids)

    def place(self, tcp, orientation, *, teleport):
        pose = np.r_[tcp - rotation(orientation).apply(FINGER_CENTER), orientation]
        solved = self.manager.solve_ik(pose.tolist(), 0, self.robot)
        if solved["status"] != "Success":
            return {"ok": False, "ik": str(solved["status"]), "target_tcp": tcp.tolist()}
        joints = torch.as_tensor(solved["joint_value"], dtype=torch.float32, device=self.art.device).reshape(1, -1)
        ids = self.robot.arm_joint_indices
        lim = self.art.data.soft_joint_pos_limits[0, ids]
        margin = float(torch.minimum(joints[0]-lim[:,0], lim[:,1]-joints[0]).min())
        if not np.isfinite(margin) or margin < 0.:
            return {"ok": False, "reason": "soft joint limits", "joint_margin_rad": margin}
        self.art.set_joint_position_target(joints, joint_ids=ids, env_ids=self.ids)
        self.art.set_joint_velocity_target(torch.zeros_like(joints), joint_ids=ids, env_ids=self.ids)
        if teleport:
            self.art.write_joint_state_to_sim(joints, torch.zeros_like(joints), joint_ids=ids, env_ids=self.ids)
        self.step(20, render=True)
        after = self.observe()
        error = float(np.linalg.norm(after["tcp"][self.arm_idx] - tcp))
        angular_error = float(np.degrees((rotation(orientation).inv() * rotation(after["poses"][self.arm_idx,3:])).magnitude()))
        return {"ok": error < .025 and angular_error < 15., "ik": "Success", "joint_margin_rad": margin,
                "error_m": error, "error_deg": angular_error, "target_tcp": tcp.tolist()}

    def drawer_geometry(self):
        """Unproject the measured handle ROI onto this asset's actual USD surface."""
        from pxr import Usd, UsdGeom

        layout = self.env.scene_manager.layout_manager
        name = layout.get_instance_name(0, "drawer")
        drawer = layout.get_scene_object(0, name)
        root = drawer.stage.GetPrimAtPath(drawer.usd_prim_path)
        xforms = UsdGeom.XformCache()
        surfaces = []
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            transform = np.asarray(xforms.GetLocalToWorldTransform(prim), dtype=float)
            world = points @ transform[:3,:3] + transform[3,:3]
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            triangles = []
            offset = 0
            for count in mesh.GetFaceVertexCountsAttr().Get():
                face = indices[offset:offset+count]
                triangles.extend((face[0], face[i], face[i+1]) for i in range(1,count-1))
                offset += count
            if triangles:
                surfaces.append(world[np.asarray(triangles)])
        if not surfaces:
            return None, {"source": "no USD triangles", "prim": str(root.GetPath())}
        t = np.concatenate(surfaces)
        e1, e2 = t[:,1]-t[:,0], t[:,2]-t[:,0]
        cam = json.loads((self.source / "cabinet_camera.json").read_text())
        outer = np.array(cam["extrinsic"])
        intr = np.array(cam["intrinsic"])
        origin = outer[:3,3]
        delta = origin - t[:,0]
        q = np.cross(delta, e1)
        hits = []
        for u in (84, 92, 100, 108, 112, 116, 124, 132, 140):
            for v in (132, 136, 140, 142, 144, 148, 152):
                camera_ray = np.linalg.solve(intr, [u,v,1.]) * [1.,-1.,-1.]
                ray = outer[:3,:3] @ camera_ray
                ray /= np.linalg.norm(ray)
                h = np.cross(ray, e2)
                det = np.einsum("ij,ij->i", e1, h)
                valid = np.abs(det)>1e-9
                inv = np.divide(1.,det,out=np.zeros_like(det),where=valid)
                b1 = np.einsum("ij,ij->i",delta,h) * inv
                b2 = np.einsum("ij,j->i",q,ray) * inv
                depth = np.einsum("ij,ij->i",e2,q) * inv
                keep = valid & (b1>=0) & (b2>=0) & (b1+b2<=1.) & (depth>0)
                if keep.any():
                    hits.append({"pixel": [u,v], "xyz": (origin+depth[keep].min()*ray).tolist()})
        if hits:
            best = min(hits, key=lambda h: np.linalg.norm(np.array(h["pixel"])-[112,141]))
            return np.asarray(best["xyz"]), {"source": "nearest USD surface in the head-camera handle ROI",
                                            "prim": str(root.GetPath()), "triangles": len(t), "hits": hits}
        return None, {"source": "camera rays in the handle ROI missed the USD surface",
                      "prim": str(root.GetPath()), "triangles": len(t), "hits": hits}

    def prepare(self):
        if self.label == "drawer":
            self.reference, geometry = self.drawer_geometry()
            self.setup["geometry"] = geometry
            self.setup["static_asset"] = True
            if self.mode.startswith("drawer_far") or self.mode in REPLAY_VARIANTS:
                self.setup["valid"] = True
                self.setup["placement"] = "native reset"
                return
            if self.reference is None:
                self.setup["valid"] = False
                return
            orientation = np.roll(Rotation.from_euler("ZX", [90., -80.], degrees=True).as_quat(), 1)
            start = self.reference + [0.012, -0.095, 0.018]
        else:
            frame = 70 if self.label == "garage" else 192
            self.reference, orientation = make_ref(self.source, frame, self.arm_idx)
            nominal = ([-.28082248,-.17742552,.8557] if self.label == "garage"
                       else [.30436394,-.19801977,.78339617])
            self.reference += self.prior["positions"][self.label] - nominal
            if self.label == "mouse":
                self.reference += [-.018,.012,0.]
            start = self.reference + [0., -.008, .068]
            self.setup["fixture_observation_frame"] = frame

        self.set_gripper(1.)
        self.setup["placement"] = self.place(start, orientation, teleport=True)
        pre = self.observe()
        moved = {label: float(np.linalg.norm(pre["positions"][label]-self.prior["positions"][label])) for label in OBJECTS}
        self.setup["object_drift_m"] = moved
        self.setup["valid"] = self.setup["placement"]["ok"] and max(moved.values()) < .015 and pre["open"] > .8
        if not self.setup["valid"] or self.mode not in ("garage_hold", "garage_release"):
            return

        self.setup["approach"] = self.place(self.reference, orientation, teleport=False)
        self.set_gripper(0.)
        self.step(28)
        self.setup["lift"] = self.place(self.reference + [0.,0.,.065], orientation, teleport=False)
        after = self.observe()
        self.step(15, render=True)
        settled = self.observe()
        lift = settled["positions"][self.label][2] - self.prior["positions"][self.label][2]
        stable = float(np.linalg.norm(settled["positions"][self.label]-after["positions"][self.label]))
        self.setup["grasp_check"] = {"lift_m": float(lift), "hold_drift_m": stable, "open": settled["open"]}
        self.setup["valid"] = self.setup["lift"]["ok"] and lift >= .035 and stable < .012 and settled["open"] < .7
        if self.setup["valid"]:
            self.robust_grasp = settled["positions"][self.label]-settled["tcp"][self.arm_idx]

    def start(self):
        self.prepare()
        self.start_state = self.observe()
        self.steps = []
        self.record()

    def replay(self):
        result_root = self.path.parents[2] / "Steer-S1-RoboDojo-drawer"
        name = REPLAY_VARIANTS[self.mode]
        actions = np.load(result_root / f"{name}.npz")["actions"]
        source = json.loads((result_root / "input.json").read_text())
        source_tcp = np.asarray(source["state"]).reshape(2,10)[:,:3] @ WORLD_TO_CANONICAL
        error = float(np.linalg.norm(source_tcp-self.start_state["tcp"], axis=-1).max())
        self.setup["source_tcp_discrepancy_m"] = error
        self.setup["source_chunk"] = name
        self.setup["valid"] = error <= .01
        if not self.setup["valid"]:
            return
        for eef in actions:
            native = eef20d_to_robodojo_link6_16d(eef).astype(np.float32)
            action = {a+"_"+k: native[i:j] for a, k, i, j in (
                ("left", "ee_pose", 0, 7), ("left", "ee_joint_state", 7, 8),
                ("right", "ee_pose", 8, 15), ("right", "ee_joint_state", 15, 16))}
            self.env.get_obs_batch([0])
            if self.env.is_episode_end():
                break
            self.env.take_action_batch([action], [0])

    def record(self, requested=None):
        row = self.observe()
        if requested is not None:
            row["request"] = requested
        self.steps.append(row)

    def finish(self):
        tcps = np.array([r["tcp"][self.arm_idx] for r in self.steps])
        obj = np.array([r["positions"][self.label] for r in self.steps])
        z = obj[:,2]
        opens = np.array([r["open"] for r in self.steps])
        offset = np.linalg.norm(tcps-obj, axis=-1)
        metrics = {"min_measured_open": float(opens.min()), "final_measured_open": float(opens[-1]),
                   "tcp_travel_m": float(np.linalg.norm(np.diff(tcps,axis=0),axis=1).sum()),
                   "object_lift_from_table_m": float(z.max()-self.prior["positions"][self.label][2])}
        success = None
        if self.setup.get("valid") and not self.setup.get("execution_error") and len(self.steps) > 1:
            if self.label == "drawer":
                if self.reference is not None:
                    dist = np.linalg.norm(tcps-self.reference, axis=1)
                    metrics["roi_surface_start_dist_m"] = float(dist[0])
                    metrics["roi_surface_min_dist_m"] = float(dist.min())
                    metrics["near_and_closed"] = bool(np.any((dist < .055) & (opens < .7)))
                    success = bool(dist.min() < .055 and dist[0]-dist.min() >= .025)
                metrics["wrong_object_lift_m"] = {
                    label: max(float(r["positions"][label][2]-self.prior["positions"][label][2]) for r in self.steps)
                    for label in ("garage","mouse")
                }
            elif self.mode.endswith("_pick"):
                good = (z-self.prior["positions"][self.label][2] >= .025) & (offset <= .085) & (opens < .75)
                metrics["clear_grasp_frames"] = int(good.sum())
                success = bool(np.any(np.convolve(good.astype(int), np.ones(5, dtype=int), mode="valid") >= 5)) if len(good) >= 5 else False
            elif self.mode.endswith("_hold"):
                slip = np.linalg.norm(obj-tcps-self.robust_grasp, axis=1)
                metrics["final_slip_m"] = float(slip[-1])
                metrics["delta_height_m"] = float(z[-1]-z[0])
                success = bool(slip.max() < .045 and z[-1]-z[0] >= .025 and opens[-1] < .70)
            elif self.mode.endswith("_release"):
                metrics["final_tcp_object_separation_m"] = float(offset[-1])
                success = bool(abs(z[-1]-self.prior["positions"][self.label][2]) < .019 and offset[-1] > .075 and opens[-1] > .8)
        def encode(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(type(value))
        self.path.write_text(json.dumps({
            "mode": self.mode, "instruction": self.instruction, "layout": 2, "setup": self.setup,
            "initial": self.prior, "oracle_reference": self.reference, "metrics": metrics,
            "success": success, "num_actions": len(self.steps)-1, "trace": self.steps,
        }, default=encode, indent=2) + "\n")



def install():
    """Install at the EvalEnv factory boundary after Isaac has started."""
    from isaaclab.app import AppLauncher
    from env.seed_manager.seed_manager import SeedManager

    modes = os.environ["EXP0_ORACLE_CASES"].split(",")
    modes_by_seed = {2 + i * 10000: mode for i, mode in enumerate(modes)}
    case_root = Path(os.environ["EXP0_ORACLE_OUTPUT"])
    source = Path(os.environ["EXP0_DRAWER_REPLAY"])
    init_seeds = SeedManager.init_eval

    @wraps(init_seeds)
    def seed_aliases(self, *args, **kwargs):
        init_seeds(self, *args, **kwargs)
        excluded = {int(i) for items in (*args, *kwargs.values()) if items for i in items}
        self.seed_info.update({seed: self.seed_info[2] for seed in modes_by_seed})
        self.seed_list = [seed for seed in modes_by_seed if seed not in excluded]
        self.st_idx, self.idx, self.ed_idx = 0, 0, len(self.seed_list)

    SeedManager.init_eval = seed_aliases
    app_init = AppLauncher.__init__

    @wraps(app_init)
    def patch_after_app(self, *args, **kwargs):
        app_init(self, *args, **kwargs)
        eval_module = importlib.import_module("src.eval_client.eval_env")
        original = eval_module.create_eval_env

        @wraps(original)
        def create(*args, **kwargs):
            env = original(*args, **kwargs)
            evaluate = env.eval_one_episode_batch if env.eval_batch else env.eval_one_episode
            run_reward = env.run_reward
            native_actions = env.take_action_batch

            def mode():
                if not env.env_seeds or env.env_seeds[0] is None:
                    return modes[0]
                return modes_by_seed[int(env.env_seeds[0])]

            def configure_episode():
                env.step_lim = 32 if mode() in REPLAY_VARIANTS else 96
                run_reward()

            def take_action_batch(actions_list, env_idx_list=None):
                native_actions(actions_list, env_idx_list)
                env.exp0_trial.record(actions_list[0])

            def run_oracle():
                name = mode()
                dest = case_root / name
                dest.mkdir(parents=True, exist_ok=True)
                trial = OracleTrial(env, name, dest / "measurement.json", source)
                env.exp0_trial = trial
                trial.setup["native_video_index"] = len(env.eval_result["details"])
                video_dir = case_root / os.environ.get("EXP0_ATTEMPT", "a800") / "videos" / env.task_name
                trial.setup["native_video_directory"] = str(video_dir)
                try:
                    trial.start()
                    print(f"[oracle] {name} setup {trial.setup}", flush=True)
                    if trial.setup.get("valid"):
                        if name in REPLAY_VARIANTS:
                            trial.replay()
                        else:
                            evaluate()
                except Exception as exc:
                    trial.setup["execution_error"] = f"{type(exc).__name__}: {exc}"
                    if not trial.steps:
                        trial.steps.append(trial.prior)
                    raise
                finally:
                    if trial.steps:
                        trial.finish()

            env.gen_instruction = lambda env_idx: [CASES[mode()][-1]]
            env.run_reward = configure_episode
            env.take_action_batch = take_action_batch
            env.eval_one_episode_batch = run_oracle
            env.eval_one_episode = run_oracle
            return env

        eval_module.create_eval_env = create

    AppLauncher.__init__ = patch_after_app
