#!/usr/bin/env python3
"""Archive project assets by their relative path; evict only explicitly released files."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
from tempfile import TemporaryDirectory
import time


CONFIG = Path(__file__).with_name("storage.json")
BLOCK = 8 * 1024**2
TRANSIENT = (".tmp", ".partial", ".incomplete", ".lock", ".pid")
TERMINAL = {"completed", "failed", "stopped", "cancelled", "canceled", "terminated", "killed"}


def read(path, default):
    return json.loads(path.read_text()) if path.is_file() else default


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(path):
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode):
        raise ValueError(f"Expected a regular file: {path}")
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def relative(value):
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected project-relative key: {value}")
    if any(c < " " for c in str(path)) or any(c in value for c in ("#", "?")):
        raise ValueError(f"Unsupported character in object name: {value!r}")
    return path


class Watchdog:
    def __init__(self, config, dry=False):
        self.config = config
        roots = [Path(p)/config["project"] for p in config["vepfs_team_roots"]]
        override = os.environ.get("TEAM_ROOT")
        if override:
            roots = [Path(override)/config["project"]]
        self.root = next((p.resolve() for p in roots if (p/"code/watchdog").is_dir()), None)
        if self.root is None:
            raise ValueError("No configured vePFS project root is mounted")
        self.state = self.root/".storage_watchdog"
        self.state.mkdir(exist_ok=True)
        self.dry = dry
        self.cutoff = time.time() - 3600 * config["minimum_age_hours"]
        self.deadline = time.monotonic() + 60 * config["max_minutes"]
        self.limit = int(config["max_upload_gib"] * 1024**3)
        self.url = config["tos_team_uri"].rstrip("/") + "/" + config["project"]
        tos_root = os.environ.get("TOS_TEAM_ROOT")
        mounts = [tos_root] if tos_root else config["tos_team_mounts"]
        self.mounts = [Path(p)/config["project"] for p in mounts]
        self.env = {k:v for k,v in os.environ.items() if not k.lower().endswith("_proxy")}
        self.uploaded = 0
        self.catalog_file = self.state/"catalog.json"
        self.catalog = {}
        self.terminal = {}

    def local_path(self, key):
        path = self.root.joinpath(*relative(key).parts)
        if path.resolve() != path:
            raise ValueError(f"Symlinked storage path: {key}")
        return path

    def tos(self, *args):
        remaining = max(1, int(self.deadline-time.monotonic()))
        return subprocess.run([self.config["tosutil"], *map(str, args)], env=self.env,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, timeout=remaining)

    def remote_info(self, key):
        uri = self.url + "/" + key
        result = self.tos("stat", uri, "-sbh")
        if result.returncode and "Status [404]" in result.stdout:
            return None
        size = re.search(r"(?m)^Size:\s+([0-9]+)\s*$", result.stdout)
        digest = re.search(r"(?m)^\s+sha256=([0-9a-f]{64})\s*$", result.stdout)
        if result.returncode or size is None:
            raise RuntimeError(f"ToS stat failed for {key} (exit {result.returncode})")
        return int(size[1]), digest[1] if digest else None

    def archive(self, key):
        path = self.local_path(key)
        before = fingerprint(path)
        if path.stat().st_mtime > self.cutoff:
            return "young"
        if self.catalog.get(key, {}).get("fingerprint") == before:
            return "catalogued"
        if before[2] > self.limit-self.uploaded:
            return "budget"
        if self.dry:
            self.uploaded += before[2]
            return "would_archive"
        digest = checksum(path)
        if fingerprint(path) != before:
            raise ValueError(f"File changed during checksum: {key}")
        remote = self.remote_info(key)
        if remote is None:
            uri = self.url + "/" + key
            result = self.tos("cp", path, uri, "-p=4", "-vchecksum",
                              "-meta=sha256:" + digest, "-cpd=" + str(self.state/"transfers"))
            if result.returncode:
                raise RuntimeError(f"ToS upload failed for {key} (exit {result.returncode})")
            self.uploaded += before[2]
            remote = self.remote_info(key)
        if remote != (before[2], digest):
            raise ValueError(f"ToS object differs or lacks SHA-256 metadata: {key}")
        if fingerprint(path) != before:
            raise ValueError(f"Source changed during archival: {key}")
        self.catalog[key] = {"size":before[2], "sha256":digest, "fingerprint":before}
        return "archived"

    def completed_job(self, job):
        if not re.fullmatch(r"t-[0-9]{14}-[a-z0-9]+", job):
            raise ValueError(f"Invalid MLP job ID: {job}")
        if job not in self.terminal:
            r = subprocess.run([self.config["mlp"], "job", "get", "--id", job, "-o", "json"],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
            if r.returncode:
                raise RuntimeError(f"Cannot verify MLP job {job}")
            output = "\n".join(line for line in r.stdout.splitlines() if not line.startswith("[Metrics"))
            status = json.loads(output)["Status"]
            if isinstance(status, dict):
                status = status["State"]
            self.terminal[job] = status.lower() in TERMINAL
        return self.terminal[job]

    def evict(self, entry):
        key, digest = entry["path"], entry["sha256"]
        path = self.local_path(key)
        if not path.exists():
            return "already_absent", 0
        if (relative(key).parts[0] not in {"dataset", "ckpt", "experiments"}
                or not re.fullmatch(r"[0-9a-f]{64}", digest) or not entry["reason"].strip()
                or not entry["jobs"]):
            raise ValueError(f"Incomplete release declaration: {key}")
        before = fingerprint(path)
        if before[-2] / 1e9 > self.cutoff or not all(map(self.completed_job, entry["jobs"])):
            return "protected", 0
        if self.remote_info(key) != (before[2], digest):
            raise ValueError(f"Verified ToS object required before eviction: {key}")
        remote = next((m/key for m in self.mounts if (m/key).is_file()), None)
        if remote is None or checksum(remote) != digest or checksum(path) != digest:
            raise ValueError(f"ToS readback and local SHA-256 must match: {key}")
        if fingerprint(path) != before:
            raise ValueError(f"Source changed during eviction verification: {key}")
        if path.stat().st_nlink != 1:
            return "linked", 0
        if self.dry:
            return "would_evict", before[2]
        blocks = path.stat().st_blocks
        path.unlink()
        return "evicted", blocks * 512

    def restore(self, key):
        dest = self.local_path(key)
        info = self.remote_info(key)
        if info is None or info[1] is None:
            raise ValueError(f"ToS object with SHA-256 is required: {key}")
        size, digest = info
        if dest.exists():
            if dest.stat().st_size == size and checksum(dest) == digest:
                return "already_present"
            raise ValueError(f"Existing local file differs: {key}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".hydrate-", dir=dest.parent) as scratch:
            temp = Path(scratch)/dest.name
            result = self.tos("cp", self.url + "/" + key, temp, "-p=4", "-vchecksum",
                              "-cpd=" + str(self.state/"transfers"))
            if result.returncode or temp.stat().st_size != size or checksum(temp) != digest:
                raise ValueError(f"Restored file failed verification: {key}")
            os.link(temp, dest)
        return "restored"

    def paths(self):
        excluded = {self.local_path(p) for p in self.config["rebuildable_archive_exclusions"]}
        for root in self.config["archive_roots"]:
            for directory, subdirs, files in os.walk(self.local_path(root)):
                subdirs[:] = sorted(d for d in subdirs if not d.startswith(".") and Path(directory)/d not in excluded)
                for name in sorted(files):
                    p = Path(directory)/name
                    if name.startswith(".") or name.endswith(TRANSIENT) or p.is_symlink():
                        continue
                    yield p.relative_to(self.root).as_posix()

    def run(self):
        self.catalog = read(self.catalog_file, {})
        result = {"started_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "archive_uri":self.url, "mode":"dry" if self.dry else "apply",
                  "counts":{}, "errors":[], "evictions":[], "released_bytes":0}
        for entry in self.config["evictions"]:
            try:
                status, n = self.evict(entry)
                result["evictions"].append({"path":entry["path"],"status":status,"released_bytes":n})
                result["released_bytes"] += n if status == "evicted" else 0
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                result["errors"].append(str(error))
        updated = 0
        for key in self.paths():
            if time.monotonic() >= self.deadline or self.uploaded >= self.limit:
                break
            try:
                status = self.archive(key)
                counts = result["counts"]
                counts[status] = counts.get(status, 0) + 1
                if status == "archived":
                    updated += 1
                    if updated % 32 == 0:
                        save(self.catalog_file, self.catalog)
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                result["errors"].append(str(error))
                if len(result["errors"]) >= 20:
                    break
        if not self.dry:
            save(self.catalog_file, self.catalog)
        result["uploaded_bytes" if not self.dry else "would_archive_bytes"] = self.uploaded
        save(self.state/("dry-status.json" if self.dry else "status.json"), result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return bool(result["errors"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.add_subparsers(dest="command", required=True)
    run = args.add_parser("run")
    run.add_argument("--apply", action="store_true")
    restore = args.add_parser("restore")
    restore.add_argument("paths", nargs="+")
    a = parser.parse_args()
    w = Watchdog(read(a.config, None), dry=a.command=="run" and not a.apply)
    with (w.state/"lock").open("a") as lock:
        mode = fcntl.LOCK_EX | (fcntl.LOCK_NB if a.command == "run" else 0)
        try:
            fcntl.flock(lock, mode)
        except BlockingIOError:
            print("Storage watchdog busy; skipped.", flush=True)
            return 0
        if a.command == "restore":
            for key in a.paths:
                key = relative(key).as_posix()
                print(key, w.restore(key), flush=True)
            return 0
        return int(w.run())


if __name__ == "__main__":
    raise SystemExit(main())
