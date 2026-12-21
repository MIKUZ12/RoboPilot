"""Orchestrate the training codec and independent simulator processes. No policy."""

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from rt37_visual.light_format import digest
from rt37_visual.relight import write_json
from .protocol import Case


def read(path):
    return json.loads(path.read_text())


def worker(root, mode, python):
    # A fresh simulator also isolates the planner's internal cache and native threads.
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(
            None, (str(Path(__file__).resolve().parents[1]), env.get("SIM_PYTHONPATH"))
        )
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["ROBOTWIN_PATH"] = str(Path(env["ROBOTWIN_PATH"]).resolve(strict=True))
    if "ROBOTWIN_OBJECTS" in env:
        env["ROBOTWIN_OBJECTS"] = str(
            Path(env["ROBOTWIN_OBJECTS"]).resolve(strict=True)
        )
    print("RoboTwin", mode, root.name, flush=True)
    with tempfile.TemporaryDirectory(prefix="table-") as tmp:
        env["ROBOTWIN_RUNTIME_ROOT"] = tmp
        with (root / (mode + ".log")).open("x") as log:
            run = subprocess.run(
                [str(python), "-u", "-m", "rt37_table_drop.worker", str(root), mode],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    if run.returncode:
        raise RuntimeError(
            f"Simulator exit {run.returncode}. Inspect {root / (mode + '.log')}"
        )


def source(task, episode, mm, expert):
    from rt37_cos10.stage import W, samples
    from .labels import STATS

    base = (
        Path(os.environ["ROBOTWIN_CLEAN_ROOT"])
        / task
        / "aloha-agilex_clean_50"
        / "aloha-agilex_clean_50"
    )
    seeds = [int(s) for s in (base / "seed.txt").read_text().split()]
    if len(seeds) != 50 or len(set(seeds)) != 50:
        raise ValueError("Expected 50 distinct Clean training seeds")
    case = Case(task, episode, seeds[episode], mm, expert)
    uid = f"{task}__episode{episode}"
    path = base / "data" / f"episode{episode}.hdf5"
    state = W / "states" / (uid + ".npy")
    prompts = W / "states" / (uid + ".json")
    stats = W / "manifests" / STATS
    (row,) = [r for r in samples() if r["episode_uid"] == uid]
    if row["task_name"] != task or digest(path) != row["sha256"]:
        raise ValueError("Clean episode differs from manifest")
    return case, path, stats, state, prompts


def execute(args):
    from . import labels

    case, original, stats, state, prompts = source(
        args.task, args.episode, args.drop_mm, args.expert
    )
    root = args.output.resolve() / case.uid
    for key in ("ROBOTWIN_CLEAN_ROOT", "ROBOTWIN_PATH", "ROBOTWIN_OBJECTS"):
        if key in os.environ and root.is_relative_to(Path(os.environ[key]).resolve()):
            raise ValueError("Use an independent output directory")
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "case.json", asdict(case))
    info = dict(
        case=asdict(case),
        uid=case.uid,
        split=case.split,
        source_sha256=digest(original),
        stats_sha256=digest(stats),
        prompts_sha256=digest(prompts),
        train_weight=0,
        candidate=False,
        rebuilt=False,
    )

    def finish(reason):
        info["reason"] = reason
        write_json(root / "result.json", info)
        print(root / "result.json", reason, flush=True)
        return info

    worker(root, "joint", args.sim_python)
    joint = read(root / "joint.json")
    info["joint"] = joint
    if not (root / "joint.npz").is_file():
        if joint["passed"] or joint["reason"] not in {"setup", "plan"}:
            raise ValueError("Missing joint trace")
        return finish(joint["reason"])
    codec = labels.assess(root, stats)
    info["labels"] = codec
    if not (joint["passed"] and codec["passed"]):
        return finish(joint["reason"] if not joint["passed"] else codec["reason"])

    if args.controls:
        labels.controls(case, root, original, stats, state)
    variants = ("clean", "limited", "proposed") if args.controls else ("proposed",)
    for mode in variants:
        worker(root, mode, args.sim_python)
        trace = read(root / (mode + "_trace.json"))
        cmd = np.load(root / (mode + ".npy"), allow_pickle=False)

        sha = hashlib.sha256(cmd.tobytes()).hexdigest()
        if sha != trace["command_sha256"] or (
            mode == "proposed" and sha != codec["command_sha256"]
        ):
            raise ValueError("Controller command mismatch")
        info[mode] = dict(
            read(root / (mode + ".json")),
            issued=trace["issued"],
            commands=trace["commands"],
            command_sha256=sha,
        )
    if not info["proposed"]["passed"]:
        return finish(info["proposed"]["reason"])
    info["candidate"] = True
    if args.rebuild or args.capture:
        (root / "capture").mkdir()
        worker(root, "capture", args.sim_python)
        info["capture_sha256"] = digest(root / "capture" / "episode0.hdf5")
        if args.rebuild:
            from .rebuild import rebuild

            if (
                digest(stats) != info["stats_sha256"]
                or digest(prompts) != info["prompts_sha256"]
            ):
                raise ValueError("Statistics or instructions changed")
            info["data"] = rebuild(root, case, stats, prompts)
            info["rebuilt"] = True
    return finish("pass")
