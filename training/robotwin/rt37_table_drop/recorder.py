"""Native 250 Hz contact recording and optional three-camera capture in RoboTwin."""

import cv2
import h5py
import numpy as np
from rt37_visual.light_replay import eef

FINGERS = ("fl_link7", "fl_link8", "fr_link7", "fr_link8")
IMPULSE = 1e-7
CAMS = ["head_camera", "left_camera", "right_camera"]


def pose(obj):
    p = obj.get_pose()
    return np.r_[p.p, p.q]


class Trace:
    """Observe impulses and the moved object at every native physics step."""

    def __init__(self, e, task):
        self.env = e
        self.scene = e.scene
        self.obj, self.target = (
            (e.mug, e.rack) if task == "hanging_mug" else (e.box, e.target_box)
        )
        self.oname = self.obj.get_name()
        self.tname = self.target.get_name()
        assert set(FINGERS) <= set(e.robot.gripper_name), e.robot.gripper_name
        self.bits = {
            name: 1 << j for j, name in enumerate(FINGERS + ("table", self.tname))
        }
        self.poses = [pose(self.obj)]
        self.codes = [0]
        self.ticks = []
        self.ee = []
        self.failed = [[], []]
        self.handles = {}
        self.task = task
        self.finger_table = [0]

    def __getattr__(self, key):
        return getattr(self.scene, key)

    def step(self):
        self.scene.step()
        self.poses.append(pose(self.obj))
        code = 0
        table = 0
        for c in self.scene.get_contacts():
            a, b = c.bodies[0].entity.name, c.bodies[1].entity.name
            if self.oname in (a, b):
                k = b if a == self.oname else a
                if k in self.bits and any(
                    np.linalg.norm(p.impulse) > IMPULSE for p in c.points
                ):
                    code |= self.bits[k]
            elif "table" in (a, b):
                k = b if a == "table" else a
                if k in FINGERS and any(
                    np.linalg.norm(p.impulse) > IMPULSE for p in c.points
                ):
                    table |= self.bits[k]
        self.codes.append(code)
        self.finger_table.append(table)

    def snap(self):
        self.ticks.append(len(self.codes) - 1)
        self.ee.append(eef(self.env))
        self.env.FRAME_IDX += 1

    def attach(self, is_ee):
        self.env.scene = self
        self.env._take_picture = self.snap
        if is_ee:
            for j, fn in enumerate(("left_plan_path", "right_plan_path")):
                base = getattr(self.env.robot, fn)
                self.handles[fn] = base

                def call(*args, _base=base, _j=j, **kwargs):
                    result = _base(*args, **kwargs)
                    self.failed[_j].append(result["status"] != "Success")
                    return result

                setattr(self.env.robot, fn, call)

    def detach(self):
        self.env.scene = self.scene
        del self.env._take_picture
        for fn, fn_value in self.handles.items():
            setattr(self.env.robot, fn, fn_value)

    def check(self):
        start = self.obj.get_functional_point(0, "pose").p
        if self.task == "hanging_mug":
            end = (
                self.target.get_functional_point(0, "pose").p + self.target.get_pose().p
            ) * 0.5
            end[2] = 0.86
        else:
            end = self.target.get_functional_point(1, "pose").p
        return dict(
            native=bool(self.env.check_success()),
            delta_mm=((start - end) * 1000).tolist(),
            right_open=bool(self.env.is_right_gripper_open()),
            eef=eef(self.env).tolist(),
            object=pose(self.obj).tolist(),
            tick=len(self.codes) - 1,
        )


class Recorder(Trace):
    def __init__(self, e, task, render):
        super().__init__(e, task)
        self.render = render
        self.movies = []
        self.masks = []
        self.robot = e.robot
        self.links = {
            link.get_name()
            for link in self.robot.left_entity.get_links()
            if link.get_name().startswith(("fl_link", "fr_link"))
            or link.get_name() in ("left_camera", "right_camera")
        }
        self.contacts = [0]
        self.active = list(self.robot.left_entity.get_active_joints())
        joints = list(self.robot.left_arm_joints) + list(self.robot.right_arm_joints)
        self.sel = np.asarray([self.active.index(j) for j in joints])
        self.limits = self.robot.left_entity.get_qlimits()[self.sel]
        self.q = [self.robot.left_entity.get_qpos()[self.sel]]
        self.targets = []
        self.joints = joints

    def step(self):
        # Bits 0..4 flag inter-arm, table, goal, other and same-side contact.
        super().step()
        self.q.append(self.robot.left_entity.get_qpos()[self.sel])
        self.targets.append([j.get_drive_target()[0] for j in self.joints])
        bits = 0

        def side(k):
            return "L" if k.startswith("fl_") or k == "left_camera" else "R"

        for c in self.scene.get_contacts():
            a, b = [u.entity.name for u in c.bodies]
            if a not in self.links and b not in self.links:
                continue
            if not any(np.linalg.norm(p.impulse) > IMPULSE for p in c.points):
                continue
            if a in self.links and b in self.links:
                if side(a) != side(b):
                    bits |= 1
                else:
                    bits |= 16
            elif "table" in (a, b):
                bits |= 2
            elif self.tname in (a, b):
                bits |= 4
            elif self.oname not in (a, b):
                bits |= 8
        self.contacts.append(bits)

    def snap(self):
        super().snap()
        if not self.render:
            return
        obs = self.env.get_obs()
        cams = self.env.cameras
        seg = cams.static_camera_list[cams.head_camera_id].get_picture("Segmentation")[
            :, :, 1
        ]
        self.masks.append(np.packbits(seg == self.obj.actor.per_scene_id, axis=1))
        for cam in CAMS:
            record = obs["observation"][cam]
            assert record["rgb"].shape == (240, 320, 3)
            ok, jpeg = cv2.imencode(".jpg", record["rgb"])
            assert ok
            record["rgb"] = jpeg.tobytes()
        self.movies.append(obs)

    def save_capture(self, path):
        assert self.render and len(self.movies) == len(self.ee)
        with h5py.File(path, "x") as f:
            for key in ("endpose", "joint_action"):
                for field in self.movies[0][key]:
                    f.create_dataset(
                        key + "/" + field,
                        data=np.asarray([x[key][field] for x in self.movies]),
                    )
            for camera in CAMS:
                for k in ["rgb", "intrinsic_cv", "extrinsic_cv", "cam2world_gl"]:
                    data = np.asarray(
                        [x["observation"][camera][k] for x in self.movies]
                    )
                    f.create_dataset("observation/" + camera + "/" + k, data=data)
            # Simulated segmentation is deliberately separate from the feature inputs.
            f.create_dataset("pointcloud", data=np.empty((len(self.ee), 0)))
            f.attrs["origin"] = "rt37_table_drop_candidate"
        np.savez_compressed(path.parent / "head_masks.npz", mask=np.stack(self.masks))


def dump_paths(folder, paths):
    a = {}
    for arm, arr in paths.items():
        for j, s in enumerate(arr):
            assert s["status"] == "Success"
            for k in ("position", "velocity"):
                a[f"{arm}_{j}_{k}"] = np.asarray(s[k])
        a[arm] = np.array(len(arr))
    np.savez_compressed(folder / "paths.npz", **a)


def read_paths(folder):
    with np.load(folder / "paths.npz") as f:
        return {
            arm: [
                dict(
                    status="Success",
                    position=f[f"{arm}_{j}_position"],
                    velocity=f[f"{arm}_{j}_velocity"],
                )
                for j in range(int(f[arm]))
            ]
            for arm in ["left_joint_path", "right_joint_path"]
        }
