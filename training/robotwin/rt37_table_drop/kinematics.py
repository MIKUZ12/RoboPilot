"""Cross-check measured world end poses against the native ALOHA URDF."""

import os
from pathlib import Path
import xml.etree.ElementTree as ET
import yaml
import numpy as np
from scipy.spatial.transform import Rotation


class Kinematics:
    def __init__(self, arm):
        root = Path(os.environ["ROBOTWIN_PATH"]) / "assets/embodiments/aloha-agilex"
        a = yaml.safe_load((root / "config.yml").read_text())
        assert a["gripper_bias"] == 0.12 and a["dual_arm"]
        joints = {
            r.get("name"): r
            for r in ET.parse(root / a["urdf_path"]).getroot().findall("joint")
        }
        base_pose = a["robot_pose"][0]
        self.xyz = np.array(base_pose[:3])
        self.rot = Rotation.from_quat(np.roll(base_pose[3:], -1)).as_matrix()
        # URDF link frame, already in public EEF axes. The runtime offset converts a joint frame.
        self.chain = []
        for jname in [("fl", "fr")[arm] + "_base_joint", *a["arm_joints_name"][arm]]:
            j = joints[jname]
            v = j.find("origin")
            origin = np.fromstring(v.get("xyz"), sep=" ")
            rot = Rotation.from_euler(
                "xyz", np.fromstring(v.get("rpy"), sep=" ")
            ).as_matrix()
            if not self.chain and j.get("type") == "fixed":
                self.xyz += self.rot @ origin
                self.rot = self.rot @ rot
            else:
                assert j.get("type") == "revolute"
                axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
                self.chain.append((origin, rot, axis))
        assert len(self.chain) == 6

    def forward(self, q):
        p = np.broadcast_to(self.xyz, (len(q), 3))
        R = np.broadcast_to(self.rot, (len(q), 3, 3))
        for j, (t, J, w) in enumerate(self.chain):
            p = p + R @ t
            R = R @ J @ Rotation.from_rotvec(q[:, j, None] * w).as_matrix()
        return p, R


def fk_check(q, ticks, seen):
    pos_err = []
    ang_err = []
    for arm in [0, 1]:
        p, r = Kinematics(arm).forward(q[ticks, 6 * arm : 6 * arm + 6].astype(float))
        y = seen[:, 8 * arm : 8 * arm + 8]
        pos_err.append(np.linalg.norm(p - y[:, :3], axis=1).max() * 1000)
        ang_err.append(
            np.degrees(
                (
                    Rotation.from_matrix(r).inv()
                    * Rotation.from_quat(y[:, [4, 5, 6, 3]])
                ).magnitude()
            ).max()
        )
    assert max(pos_err) < 0.002 and max(ang_err) < 0.001, (pos_err, ang_err)
    return float(max(pos_err)), float(max(ang_err))
