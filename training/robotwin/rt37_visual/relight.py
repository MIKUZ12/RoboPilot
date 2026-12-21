"""Prepare Clean replay inputs, run native rendering and publish only verified RGB clips.

Use the training environment for plan/index and the RoboTwin environment for render.
A work directory represents one immutable set of inputs and one renderer revision.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

import numpy as np

from .light_format import LIMITS, METRICS, VERSION, digest, judge, lamps, unpack


def write_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        tmp = Path(f.name)
        json.dump(data, f, sort_keys=True, allow_nan=False, indent=1)
        f.write("\n")
    tmp.replace(path)


def revision():
    return {
        key: digest(Path(__file__).with_name(key + ".py"))
        for key in ("light_format", "light_replay", "relight")
    }


def plan():
    from rt37_cos10.stage import samples

    rows = {}
    for r in samples():
        name, uid = r["task_name"], r["episode_uid"]
        if not re.fullmatch("[a-z0-9_]+", name):
            raise ValueError("Invalid task name")
        i = int(uid.split("__episode")[-1])
        if not (
            uid == f"{name}__episode{i}"
            and 0 <= i < 50
            and uid not in rows
            and len(bytes.fromhex(r["sha256"])) == 32
            and r["episode_length"] >= 2
        ):
            raise ValueError(f"Invalid or duplicate Clean record {uid}")
        rows[uid] = dict(
            task=name, i=i, uid=uid, n=int(r["episode_length"]), sha256=r["sha256"]
        )
    if len(rows) != 2500 or len({r["task"] for r in rows.values()}) != 50:
        raise ValueError("Expected 50 tasks with 50 Clean demonstrations each")
    return dict(
        version=VERSION,
        scripts=revision(),
        limits=list(LIMITS),
        metrics=list(METRICS),
        episodes=rows,
    )


def prepare(root):
    data = plan()
    for folder in ("records", "metrics", "relit_v1"):
        (root / folder).mkdir(exist_ok=True, parents=True)
    path = root / "plan.json"
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(
                "Changed sources or renderer. Use a separate working directory."
            )
    else:
        write_json(path, data)
    print(f"Prepared {len(data['episodes'])} Clean demonstrations in {root}")


def read_plan(root):
    p = json.loads((root / "plan.json").read_text())
    if (
        p["version"] != VERSION
        or p["scripts"] != revision()
        or p["limits"] != list(LIMITS)
        or p["metrics"] != list(METRICS)
    ):
        raise ValueError(
            "Mismatched renderer. Use the original code or a new working directory."
        )
    return p


def verified_record(root, row):
    """Replay pass/fail from all three cameras at every instant. A failure rejects the whole clip."""
    uid = row["uid"]
    rec = json.loads((root / "records" / (uid + ".json")).read_text())
    if (
        "error" in rec
        or type(rec["success"]) is not bool
        or type(rec["consumed"]) is not bool
        or any(rec[k] != v for k, v in row.items())
        or rec["version"] != VERSION
    ):
        raise ValueError(f"Bad source for {uid}")
    if len(bytes.fromhex(rec["joints"])) != 32 or not np.array_equal(
        rec["grey"], lamps(uid)[:, 0]
    ):
        raise ValueError(f"Unexpected joint or illumination record for {uid}")
    if rec["source_bias_m"] != (-0.1 if row["task"] == "place_dual_shoes" else 0.0):
        raise ValueError(f"Unexpected source table height for {uid}")
    with np.load(root / "metrics" / (uid + ".npz"), allow_pickle=False) as f:
        stats = f["values"]
    reasons = judge(stats, row["n"], rec["success"], rec["consumed"])
    if (
        reasons != rec["reasons"]
        or bool(reasons) == bool(rec["payload"])
        or not np.array_equal(stats.max((0, 1)), rec["top"])
        or not np.allclose(stats.mean((0, 1)), rec["mean"], rtol=0, atol=1e-10)
    ):
        raise ValueError(f"Inconsistent replay measurements for {uid}")
    if not reasons:
        path = root / "relit_v1" / (uid + ".npz")
        if path.stat().st_size != rec["bytes"] or digest(path) != rec["payload"]:
            raise ValueError(f"Wrong RGB checksum for {uid}")
        unpack(path.read_bytes(), row["n"])
    elif rec["bytes"] != 0 or rec["payload"] != "":
        raise ValueError(f"Unexpected rejected payload for {uid}")
    return rec


def publish(root):
    p = read_plan(root)
    if plan() != p:
        raise ValueError("Source manifest has changed")
    status = Counter()
    for uid, row in p["episodes"].items():
        if not (root / "records" / (uid + ".json")).exists():
            rec = dict(
                **row, version=VERSION, reasons=["not_rendered"], payload="", bytes=0
            )
        else:
            rec = verified_record(root, row)
        p["episodes"][uid] = rec
        status[",".join(rec["reasons"]) or "accepted"] += 1
    if not status["accepted"]:
        raise ValueError("No complete verified clips")
    path = root / "results" / "relight_index.json"
    write_json(path, p)
    print(path, digest(path), dict(status))


def render(root, args):
    episodes = read_plan(root)["episodes"]
    tasks = args.tasks or sorted({r["task"] for r in episodes.values()})
    ids = args.ids
    gpus = args.gpus
    for items in (tasks, ids, gpus):
        if not items or len(set(items)) != len(items):
            raise ValueError("Expected distinct tasks, episode numbers and GPU indices")
    if min(gpus) < 0 or args.chunk < 1 or args.workers_per_gpu < 1:
        raise ValueError(
            "Use nonnegative device numbers and positive chunk and worker counts"
        )
    todo = []
    for name in tasks:
        remaining = []
        for i in ids:
            uid = f"{name}__episode{i}"
            if uid not in episodes:
                raise ValueError(f"Unknown Clean episode {uid}")
            path = root / "records" / (uid + ".json")
            if path.exists() and "error" not in json.loads(path.read_text()):
                verified_record(root, episodes[uid])
                continue
            remaining.append(uid)
        for start in range(0, len(remaining), args.chunk):
            batch = remaining[start : start + args.chunk]
            todo.append((sum(episodes[uid]["n"] for uid in batch), batch))
    queue = Queue()
    for _, batch in sorted(todo, reverse=True):
        queue.put(batch)
    print("Remaining groups", len(todo), flush=True)

    def work(slot):
        gpu, replica = slot
        errors = []
        env = dict(
            os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE="1"
        )
        run = (
            Path(os.environ.get("ROBOTWIN_RUNTIME_ROOT", root / "runtime")).resolve()
            / f"gpu{gpu}_worker{replica}"
        )
        run.mkdir(parents=True, exist_ok=True)
        env["ROBOTWIN_RUNTIME_ROOT"] = str(run)
        while True:
            try:
                batch = queue.get_nowait()
            except Empty:
                return errors
            log = run / (batch[0] + ".log")
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "rt37_visual.light_replay",
                str(root),
                *batch,
            ]
            with log.open("w") as out:
                rc = subprocess.run(
                    cmd, env=env, stdout=out, stderr=subprocess.STDOUT
                ).returncode
            if rc:
                errors.append(log)
                print(f"Rendering failure, check {log}", file=sys.stderr)
            else:
                for uid in batch:
                    rec = verified_record(root, episodes[uid])
                    print(uid, rec["reasons"] or "accepted", flush=True)

    slots = [(gpu, w) for w in range(args.workers_per_gpu) for gpu in gpus]
    with ThreadPoolExecutor(min(len(slots), max(1, len(todo)))) as workers:
        failed = sum(workers.map(work, slots), [])
    if failed:
        raise RuntimeError(f"Rerun to resume incomplete groups. See {failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("plan", "render", "index"):
        cmd = modes.add_parser(name)
        cmd.add_argument(
            "root",
            type=Path,
            help="One dedicated directory for the plan, records, index and JPEGs",
        )
        if name == "render":
            cmd.add_argument("--tasks", nargs="+")
            cmd.add_argument(
                "--ids",
                type=int,
                nargs="+",
                default=[0],
                help="Episode numbers per task. Default 0",
            )
            cmd.add_argument(
                "--gpus",
                type=int,
                nargs="+",
                default=[0],
                help="Physical CUDA device indices",
            )
            cmd.add_argument(
                "--workers-per-gpu",
                type=int,
                default=1,
                help="Parallel isolated simulator processes on each GPU",
            )
            cmd.add_argument(
                "--chunk",
                type=int,
                default=5,
                help="Same-task demos per simulator process",
            )
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "render":
        render(root, args)
    elif args.mode == "plan":
        prepare(root)
    else:
        publish(root)


if __name__ == "__main__":
    main()
