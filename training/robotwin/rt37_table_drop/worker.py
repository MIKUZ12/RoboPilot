"""One isolated RoboTwin process per expert/replay pair, capture, or EE controller."""

import contextlib
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import sys
import traceback

import numpy as np
from rt37_visual.light_replay import bootstrap, settings
from rt37_visual.relight import write_json
from .kinematics import fk_check
from .protocol import BLOCK, CADENCE, Case, EARLY, HOLD, proposal, screen
from .recorder import Recorder, dump_paths, pose, read_paths


def physical(env):
    actors = [
        (str(obj.get_name()), pose(obj).tolist()) for obj in env.scene.get_all_actors()
    ]
    if len(dict(actors)) != len(actors):
        raise ValueError("Non-unique actor names")
    ids = {
        k: int(v)
        for k, v in vars(env).items()
        if k.endswith("_id") and isinstance(v, (int, np.integer))
    }
    return dict(
        actors=dict(actors),
        ids=ids,
        joints=[
            a.get_qpos().tolist()
            for a in (env.robot.left_entity, env.robot.right_entity)
        ],
    )


def same_scene(a, b):
    assert a["ids"] == b["ids"] and a["actors"].keys() == b["actors"].keys()
    assert np.max(abs(np.array(a["joints"]) - b["joints"])) < 1e-5
    for name, x in a["actors"].items():
        p = np.asarray(x)
        q = np.asarray(b["actors"][name])
        assert np.max(abs(p[:3] - q[:3])) < 1e-5
        assert min(abs(p[3:] - q[3:]).max(), abs(p[3:] + q[3:]).max()) < 1e-5


def settle(tr, steps):
    robot = tr.robot
    checks = []
    for k in range(1, steps + 1):
        for arm in (robot.left_entity, robot.right_entity):
            robot._entity_qf(arm)
        tr.step()
        if k % CADENCE == 0:
            x = tr.check()
            checks.append(
                dict(
                    t=k,
                    native=x["native"],
                    delta_mm=x["delta_mm"],
                    right_open=x["right_open"],
                )
            )
    return checks


def trace(tr):
    return dict(
        eef=np.asarray(tr.ee).reshape(-1, 16),
        ticks=np.array(tr.ticks, dtype="i4"),
        code=np.asarray(tr.codes, "u1"),
        object=np.asarray(tr.poses, dtype="f"),
        finger_table=np.asarray(tr.finger_table, "u1"),
        collision=np.asarray(tr.contacts, "u1"),
        q=np.asarray(tr.q),
        targets=np.asarray(tr.targets),
    )


def observe(env, case, mode, root):
    replay = mode in ("replay", "capture")
    ee = mode in ("clean", "limited", "proposed")
    assert mode == "plan" or replay or ee
    mm = 0 if mode == "clean" else case.drop_mm
    random.seed(case.seed)
    cfg = settings(case.task)
    cfg.update(table_height_bias=-mm / 1000, need_plan=not replay)
    if replay:
        cfg.update(read_paths(root))
    env.setup_demo(now_ep_num=case.episode, seed=case.seed, **cfg)
    assert not any(
        (
            env.random_light,
            env.crazy_random_light,
            env.random_table_height,
            env.random_head_camera_dis,
            env.cluttered_table,
            env.random_background,
        )
    )
    assert abs(env.scene.get_timestep() - 0.004) < 1e-7
    assert (
        abs(env.table_z_bias + mm / 1000) < 1e-7
        and abs(env.table.get_pose().p[2] - 0.74 + mm / 1000) < 1e-6
    )
    initial = physical(env)
    if mode not in ("clean", "plan"):
        same_scene(initial, json.loads((root / "scene.json").read_text()))
    tr = Recorder(env, case.task, mode == "capture")
    tr.attach(ee)
    try:
        if ee:
            cmd = np.load(root / (mode + ".npy"), allow_pickle=False)
            assert (
                cmd.ndim == 2
                and cmd.shape[1] == 16
                and len(cmd) > 0
                and np.isfinite(cmd).all()
            )
            env.step_lim = len(cmd)
            tr.snap()
            with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
                for vector in cmd:
                    env.take_action(vector.copy(), action_type="ee")
                    tr.snap()
                    if env.eval_success:
                        break
            assert (
                env.take_action_cnt
                == len(tr.failed[0])
                == len(tr.failed[1])
                == len(tr.ee) - 1
            )
        elif replay:
            env.play_once()
            if env.plan_success:
                assert env.left_cnt == len(
                    env.left_joint_path
                ) and env.right_cnt == len(env.right_joint_path)
        else:
            with proposal(env, case):
                env.play_once()
            if env.plan_success:
                dump_paths(
                    root,
                    dict(
                        left_joint_path=env.left_joint_path,
                        right_joint_path=env.right_joint_path,
                    ),
                )
        end = tr.check()
        if ee:
            assert end["native"] == bool(env.eval_success)
        checks = settle(tr, EARLY if mode == "plan" else HOLD)
        data = trace(tr)
        assert all(np.isfinite(x).all() for x in data.values())
        meta = dict(
            plan_ok=bool(env.plan_success and not any(map(any, tr.failed))),
            end=end,
            checks=checks,
            goal=initial["actors"]["target_box"] if case.task == BLOCK else None,
        )
        if mode == "plan":
            write_json(root / "scene.json", initial)
            if meta["plan_ok"]:
                assert data["ticks"][0] == 0 and data["ticks"][-1] == end["tick"]
                meta["fk_error_mm_deg"] = fk_check(
                    data["q"], data["ticks"], data["eef"]
                )
                low, high = tr.limits.T
                meta["joint_excess_rad"] = max(
                    float(np.maximum(low - data[k], data[k] - high).max(initial=0))
                    for k in ("q", "targets")
                )
        elif ee:
            meta.update(
                commands=len(cmd),
                issued=env.take_action_cnt,
                command_sha256=hashlib.sha256(cmd.tobytes()).hexdigest(),
                failures=[int(sum(v)) for v in tr.failed],
            )
        if mode == "capture":
            # No images are published if rerendering changes the original trajectory.
            with np.load(root / "joint.npz", allow_pickle=False) as old:
                assert all(np.array_equal(old[k], v) for k, v in data.items())
            assert meta == json.loads((root / "replay.json").read_text())
            tr.save_capture(root / "capture" / "episode0.hdf5")
        return meta, data
    finally:
        tr.detach()
        env.close_env()


def evaluate(task, meta, data, **kw):
    return screen(
        task,
        meta["end"],
        meta["checks"],
        data["code"],
        data["object"],
        data["collision"],
        meta["goal"],
        plan_ok=meta["plan_ok"],
        **kw,
    )


def run(root, mode):
    if not __debug__:
        raise RuntimeError("Use Python without -O to enable all physics checks")
    case = Case(**json.loads((root / "case.json").read_text()))
    bootstrap()
    module = importlib.import_module("envs." + case.task)
    env = getattr(module, case.task)()
    if mode == "joint":
        from envs._base_task import UnStableError

        try:
            first, path = observe(env, case, "plan", root)
        except UnStableError:
            write_json(root / "joint.json", dict(passed=False, reason="setup"))
            return
        write_json(root / "plan.json", first)
        if not first["plan_ok"]:
            write_json(root / "joint.json", dict(passed=False, reason="plan"))
            return
        replay, data = observe(env, case, "replay", root)
        write_json(root / "replay.json", replay)
        same = (
            first["end"] == replay["end"]
            and first["checks"] == replay["checks"][: EARLY // CADENCE]
            and all(np.array_equal(v, data[k][: len(v)]) for k, v in path.items())
        )
        result = evaluate(
            case.task,
            replay,
            data,
            repeated=same,
            joints_ok=first["joint_excess_rad"] < 1e-4,
        )
    elif mode == "capture":
        observe(env, case, mode, root)
        return
    else:
        meta, data = observe(env, case, mode, root)
        write_json(root / (mode + "_trace.json"), meta)
        result = evaluate(case.task, meta, data)
    np.savez_compressed(root / (mode + ".npz"), **data)
    write_json(root / (mode + ".json"), result)


if __name__ == "__main__":
    status = 0
    try:
        run(Path(sys.argv[1]).resolve(strict=True), sys.argv[2])
    except BaseException:
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)  # Native simulator threads may outlive close_env.
