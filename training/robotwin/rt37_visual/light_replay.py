"""Isolated simulator worker for rt37_visual.relight. Only use trusted RoboTwin Clean inputs.

Robot and camera poses evolve solely through native replay of the recorded joint paths.
Only the light intensities differ between the two pictures at a given physics step.
"""

import hashlib
import importlib
import io
import json
import os
import pickle
import random
import re
import sys
import time
import traceback
from pathlib import Path

import cv2
import h5py
import numpy as np
import yaml

from .light_format import CAMERAS, SOURCE, VERSION, digest, judge, lamps
from .relight import read_plan, write_json


def bootstrap():
    """Use a private work folder. Do not edit RoboTwin, its configs or assets."""
    base = Path(os.environ["ROBOTWIN_PATH"]).resolve(strict=True)
    root = Path(os.environ["ROBOTWIN_RUNTIME_ROOT"]).resolve(strict=True)
    if root == base:
        raise ValueError("Use a separate working directory")
    assets = root / "assets"
    assets.mkdir(exist_ok=True)
    entries = {p.name: p for p in (base / "assets").iterdir()}
    if "ROBOTWIN_OBJECTS" in os.environ:
        entries["objects"] = base / "assets" / "objects"
    for p in [base / "envs", base / "task_config", *entries.values()]:
        dest = (root if p.parent == base else assets) / p.name
        if p.name == "objects" and "ROBOTWIN_OBJECTS" in os.environ:
            p = Path(os.environ["ROBOTWIN_OBJECTS"]).resolve(strict=True)
        if not dest.is_symlink() and not dest.exists():
            dest.symlink_to(p, target_is_directory=p.is_dir())
        if dest.resolve() != p.resolve():
            raise ValueError(f"Unexpected asset in runtime folder {dest}")
    os.chdir(root)
    sys.path.insert(0, str(base))
    # Initialize CUDA before SAPIEN. Use RoboTwin's own cuRobo gripper interpolation.
    import torch

    torch.cuda.init()
    import warp

    if not hasattr(warp, "torch"):
        warp.torch = warp
    import sapien
    from curobo.opt.newton.lbfgs import LBFGSOpt

    def scene(engine, config):
        sapien.physx.set_scene_config(config)
        return sapien.Scene(
            [sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem("cuda:0")]
        )

    sapien.Engine.create_scene = scene
    init = LBFGSOpt.__init__

    def torch_lbfgs(self, config=None):
        init(self, config)
        self.use_cuda_kernel = False

    LBFGSOpt.__init__ = torch_lbfgs
    print(
        "RoboTwin simulator",
        torch.cuda.get_device_name(0),
        sapien.__version__,
        flush=True,
    )


def settings(task):
    cfg = yaml.safe_load(Path("task_config/demo_clean.yml").read_text())
    if cfg["embodiment"] != ["aloha-agilex"] or cfg["save_freq"] != 15:
        raise ValueError("Expected the unmodified ALOHA Clean collection settings")
    robots = yaml.safe_load(Path("task_config/_embodiment_config.yml").read_text())
    robot = robots["aloha-agilex"]["file_path"]
    config = Path(robot) / "config.yml"
    cfg.update(
        task_name=task,
        task_config="demo_clean",
        eval_mode=False,
        eval_video_log=False,
        left_robot_file=robot,
        right_robot_file=robot,
        dual_arm_embodied=True,
        left_embodiment_config=yaml.full_load(config.read_text()),
        right_embodiment_config=yaml.full_load(config.read_text()),
        save_path="./unused",
        save_data=False,
    )
    return cfg


def source_folder(task):
    return CLEAN / task / "aloha-agilex_clean_50" / "aloha-agilex_clean_50"


class Paths(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
        }
        if (module, name) not in allowed:
            raise ValueError((module, name))
        return allowed[(module, name)]


def eef(e):
    return np.asarray(
        [
            *e.get_arm_pose("left"),
            e.robot.get_left_gripper_val(),
            *e.get_arm_pose("right"),
            e.robot.get_right_gripper_val(),
        ],
        float,
    )


SPEC = {
    "place_a2b_left": ("{A}", "{B}"),
    "place_a2b_right": ("{A}", "{B}"),
    "place_object_scale": ("{B}",),
    "place_object_stand": ("{A}",),
    "put_object_cabinet": ("{A}",),
}


class Listing:
    """Preserve the RNG draw while restoring model IDs from the original scene_info."""

    def __init__(self, task, i, glob):
        self.files = glob
        p = source_folder(task) / "scene_info.json"
        self.expected = json.loads(p.read_text())[f"episode_{i}"]["info"]
        self.checksum = digest(p)
        self.targets = [self.expected[k] for k in SPEC[task]]
        self.log = []

    def glob(self, pattern):
        original = list(self.files.glob(pattern))
        item = self.targets[len(self.log)]
        name, identifier = item.split("/base")
        if (
            Path(pattern).parent.name != name
            or Path(pattern).name != "model_data*.json"
        ):
            raise ValueError("Recorded object differs from seeded object " + item)
        files = [
            p for p in original if re.fullmatch(r"model_data[0-9]+\.json", Path(p).name)
        ]
        ids = [int(Path(p).stem[len("model_data") :]) for p in files]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate shape IDs")
        # The task reads this list and samples one ID immediately. Never advance the real RNG here.
        clone = np.random.RandomState(0)
        clone.set_state(np.random.get_state())
        index = int(clone.choice(len(files)))
        target = ids.index(int(identifier))
        self.log.append(dict(expected=item, order=ids, draw=index, unfixed=ids[index]))
        files[index], files[target] = files[target], files[index]
        return files


def pack_npz(file, **data):
    tmp = file.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    tmp.replace(file)


def encode(a):
    ok, b = cv2.imencode(".jpg", a)
    assert ok and a.shape == (240, 320, 3) and a.dtype == np.uint8
    return b


def decode(b):
    a = cv2.imdecode(np.frombuffer(b, "u1"), cv2.IMREAD_COLOR)
    assert a.shape == (240, 320, 3)
    return a


def recovery_steps(task, paths):
    """The basket tasks may retry one failed motion. Let play_once consume that exact entry."""
    failures = [
        [key, j, len(arm), step["status"]]
        for key, arm in paths.items()
        for j, step in enumerate(arm)
        if step["status"] != "Success"
    ]
    if failures:
        if (
            task not in ("place_object_basket", "place_can_basket")
            or len(failures) != 1
        ):
            raise ValueError("Unexpected failure in original joint paths")
        _, j, n, flag = failures[0]
        if not (flag == "Fail" and j in (2, 3) and n == j + 4):
            raise ValueError("Unrecognized recovery sequence")
    return failures


def reference(task, i, row):
    base = source_folder(task)
    seed = int((base / "seed.txt").read_text().split()[i])
    pk = (base / "_traj_data" / f"episode{i}.pkl").read_bytes()
    paths = Paths(io.BytesIO(pk)).load()
    assert set(paths) == {"left_joint_path", "right_joint_path"}
    raw = (base / "data" / f"episode{i}.hdf5").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["sha256"]

    def calib(cam):
        return np.hstack(
            [
                np.array(h["observation/" + cam + "/" + k]).reshape(n, -1)
                for k in ("intrinsic_cv", "extrinsic_cv", "cam2world_gl")
            ]
        )

    n = row["n"]
    with h5py.File(io.BytesIO(raw), "r") as h:
        source = np.hstack(
            [
                np.column_stack(
                    [
                        h["endpose/" + k + "_endpose"][:],
                        h["endpose/" + k + "_gripper"][:],
                    ]
                )
                for k in ("left", "right")
            ]
        )
        q = h["joint_action/vector"][:]
        original = [h["observation/" + name + "/rgb"][:] for name in CAMERAS]
        cal = np.stack([calib(cam) for cam in CAMERAS], axis=1)
    assert source.shape == (n, 16) and q.shape == (n, 14) and cal.shape == (n, 3, 37)
    return seed, hashlib.sha256(pk).hexdigest(), paths, source, q, original, cal


def views(e):
    m = e.cameras
    cameras = (m.static_camera_list[m.head_camera_id], m.left_camera, m.right_camera)
    # Match Base_Task.get_obs, without rendering the unused front (fourth) camera.
    # get_config only accesses the calibration, not the front image.
    e._update_render()
    for cam in (cameras[1], cameras[2], cameras[0]):
        cam.take_picture()
    s = m.get_config()
    rgb = [
        (c.get_picture("Color")[:, :, :3] * 255).clip(0, 255).astype("u1")
        for c in cameras
    ]
    geo = [
        (
            cam.get_picture("Segmentation")[:, :, 1].copy(),
            cam.get_picture("Position")[:, :, 2].copy(),
        )
        for cam in cameras
    ]
    calibration = np.stack(
        [
            np.concatenate(
                [
                    s[cam][k].ravel()
                    for k in ("intrinsic_cv", "extrinsic_cv", "cam2world_gl")
                ]
            )
            for cam in CAMERAS
        ]
    )
    return (
        rgb,
        geo,
        calibration,
        np.asarray(
            e.robot.get_left_arm_jointState() + e.robot.get_right_arm_jointState()
        ),
    )


def collect(e, row, listing):
    start = time.monotonic()
    task, i, uid, n = (row[k] for k in ("task", "i", "uid", "n"))
    seed, pk, paths, src, q, original, cal = reference(task, i, row)
    recovery = recovery_steps(task, paths)
    cfg = settings(task)
    cfg.update(need_plan=False, **paths)
    random.seed(seed)
    e.setup_demo(now_ep_num=i, seed=seed, **cfg)
    assert (
        not e.need_plan
        and not e.random_light
        and not e.crazy_random_light
        and e.random_table_height == 0
        # This is the native clean setup of the shoe task, with no added perturbation.
        and e.table_z_bias == (-0.1 if task == "place_dual_shoes" else 0.0)
    )
    assert (
        not e.cluttered_table
        and not e.random_background
        and not e.random_head_camera_dis
    )
    assert abs(e.scene.get_timestep() - 1 / 250) < 1e-7
    lights = e.direction_light_lst + e.point_light_lst

    def color():
        return np.stack([x.get_color() for x in lights])

    def set_color(values):
        for light, rgb in zip(lights, values):
            light.set_color(rgb.tolist())
        assert np.array_equal(color(), values)

    assert np.array_equal(color(), SOURCE) and np.allclose(
        e.scene.ambient_light, [0.5] * 3
    )
    grey = lamps(uid)
    observations = []
    metrics = []

    def snap():
        t = len(metrics)
        before = eef(e)
        assert t < n and t == e.FRAME_IDX
        assert np.array_equal(color(), SOURCE)
        clean, g0, c0, q0 = views(e)
        try:
            set_color(grey)
            alt, g1, c1, q1 = views(e)
        finally:
            set_color(SOURCE)
        assert (
            np.array_equal(before, eef(e))
            and np.array_equal(q0, q1)
            and np.array_equal(c0, c1)
        )
        assert np.isfinite(c1).all()
        row_values = []
        for j in range(3):
            a0, d0 = g0[j]
            a1, d1 = g1[j]
            assert np.isfinite(d0).all() and np.isfinite(d1).all()
            jpg = encode(alt[j])
            observations.append(jpg)
            base = decode(encode(clean[j]))
            source = decode(original[j][t])
            err = cv2.absdiff(base, source)
            tile = cv2.resize(err, (20, 15), interpolation=cv2.INTER_AREA)
            row_values.append(
                [
                    abs(before - src[t]).max(),
                    abs(q0 - q[t]).max(),
                    abs(c0[j] - cal[t, j]).max(),
                    np.count_nonzero(a0 != a1),
                    np.count_nonzero(abs(d0 - d1) > 1e-6),
                    err.mean(),
                    np.count_nonzero(err > 30) / err.size,
                    tile.mean(axis=2).max(),
                    cv2.absdiff(base, decode(jpg)).mean(),
                ]
            )
        metrics.append(row_values)
        e.FRAME_IDX += 1

    e._take_picture = snap
    try:
        e.play_once()
        success = bool(e.plan_success and e.check_success())
        consumed = bool(
            e.left_cnt == len(e.left_joint_path)
            and e.right_cnt == len(e.right_joint_path)
        )
        stats = np.asarray(metrics, dtype="f8")
        reasons = judge(stats, n, success, consumed)
        record = dict(
            **row,
            seed=seed,
            joints=pk,
            version=VERSION,
            success=success,
            recovery=recovery,
            source_bias_m=float(e.table_z_bias),
            consumed=consumed,
            reasons=reasons,
            grey=grey[:, 0].tolist(),
            top=stats.max((0, 1)).tolist(),
            mean=stats.mean((0, 1)).tolist(),
            payload="",
            bytes=0,
        )
        if listing is not None:
            if (
                len(listing.log) != len(listing.targets)
                or e.info["info"] != listing.expected
            ):
                raise ValueError("Scene metadata mismatch")
            record.update(scene_info=listing.checksum, asset_mapping=listing.log)
        if not reasons:
            path = ROOT / "relit_v1" / (uid + ".npz")
            pack_npz(
                path,
                offsets=np.cumsum([0] + list(map(len, observations)), dtype=np.int64),
                data=np.concatenate(observations),
            )
            record.update(payload=digest(path), bytes=path.stat().st_size)
        pack_npz(ROOT / "metrics" / (uid + ".npz"), values=stats)
        write_json(ROOT / "records" / (uid + ".json"), record)
        print(
            "FINISHED",
            uid,
            reasons,
            round(time.monotonic() - start, 1),
            np.round(record["top"], 6),
            flush=True,
        )
    finally:
        del e._take_picture
        e.close_env(clear_cache=(i % 5 == 4))


def main(uids):
    if not __debug__:
        raise RuntimeError("Replay checks require Python without -O")
    rows = read_plan(ROOT)["episodes"]
    task = rows[uids[0]]["task"]
    if not all(rows[k]["task"] == task for k in uids) or not re.fullmatch(
        "[a-z0-9_]+", task
    ):
        raise ValueError("One valid task per worker")
    cv2.setNumThreads(1)
    bootstrap()
    module = importlib.import_module("envs." + task)
    make = getattr(module, task)
    env = make()
    failed = False
    for uid in uids:
        row = rows[uid]
        listing = None
        try:
            if task in SPEC:
                listing = Listing(task, row["i"], module.glob)
                module.glob = listing
            collect(env, row, listing)
        except Exception as exc:
            traceback.print_exc()
            failed = True
            write_json(
                ROOT / "records" / (uid + ".json"),
                dict(**row, error=str(exc)[:250], reasons=["exception"]),
            )
            env = make()
        finally:
            if listing is not None:
                module.glob = listing.files
    return int(failed)


if __name__ == "__main__":
    ROOT = Path(sys.argv[1]).resolve(strict=True)
    CLEAN = Path(os.environ["ROBOTWIN_CLEAN_ROOT"]).resolve(strict=True)
    try:
        rc = main(sys.argv[2:])
    except BaseException:
        traceback.print_exc()
        rc = 1
    # SAPIEN may leave non-daemon native threads after closing the scene.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
