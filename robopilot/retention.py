"""Rotate only recorded, committed RoboPilot BF16 ZeRO-2 checkpoints."""
import argparse
import fcntl
import json
import logging
import re
import time
import zipfile
from pathlib import Path

MODEL = "mp_rank_00_model_states.pt"


def committed(run):
    tags = set()
    with (run / "metrics.jsonl").open() as f:
        for line in f:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            if row.get("event") in ("restored", "checkpoint"):
                tag = row["checkpoint"]
                if re.fullmatch(r"step_[0-9]{6,}", tag) and int(tag[5:]) == row["step"]:
                    tags.add(tag)
    return sorted(tags, key=lambda tag: int(tag[5:]))


def rotate(run):
    run = Path(run)
    root = run / "checkpoints"
    if root.is_symlink() or run.is_symlink():
        raise ValueError("Expected a real run and checkpoint directory")
    status = run / "retention.json"
    with (run / "retention.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        latest = (root / "latest").read_text().strip()
        if status.exists() and json.loads(status.read_text())["latest"] == latest:
            return
        tags = committed(run)
        if not tags or latest != tags[-1]:
            return  # 'latest' can move before the rank-0 post-barrier event.
        meta = json.loads((run / "run.json").read_text())
        if meta["engine"]["zero_optimization"]["stage"] != 2 or not meta["engine"]["bf16"]["enabled"]:
            raise ValueError("Unexpected DeepSpeed layout")
        shards = [f"bf16_zero_pp_rank_{i}_mp_rank_00_optim_states.pt" for i in range(meta["ranks"])]
        if not shards or any((root / tag).is_symlink() for tag in tags):
            raise ValueError("Unexpected checkpoint paths")
        required = [root / latest / name for name in shards]
        required.extend(root / tag / MODEL for tag in tags[-2:])
        # Check the archive trailers without loading weights or reading tensor data.
        for p in required:
            if p.is_symlink() or not p.is_file() or not zipfile.is_zipfile(p):
                raise ValueError(f"Retention deferred: incomplete {p}")
        if (root / "latest").read_text().strip() != latest:
            return
        removed = []
        for tag in tags[:-1]:
            directory = root / tag
            if not directory.is_dir():
                continue
            for name in shards + ([MODEL] if tag not in tags[-2:] else []):
                p = directory / name
                if p.is_file() and not p.is_symlink():
                    size = p.stat().st_size
                    p.unlink()
                    removed.append((tag, name, size))
            if not any(directory.iterdir()):
                directory.rmdir()
        result = dict(time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      latest=latest, models=tags[-2:], optimizer=latest,
                      released_bytes=sum(x[2] for x in removed), removed=removed)
        with (run / "retention.jsonl").open("a") as f:
            f.write(json.dumps(result)+"\n")
        tmp = status.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2)+"\n")
        tmp.replace(status)
        print(json.dumps(result), flush=True)


def after_save(run):
    try:
        rotate(run)
    except (OSError, ValueError, KeyError):
        logging.exception("Checkpoint saved; retention will retry on the next save")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    rotate(parser.parse_args().run)
