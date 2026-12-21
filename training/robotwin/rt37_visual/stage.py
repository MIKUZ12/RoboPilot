"""Validate the original Clean index, verify each RGB-only sidecar and optionally stage it locally."""

import argparse
import hashlib
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .dataset import load_index
from .light_format import digest, unpack
from .ops import config


def verify_one(source, uid, payload, target=None, decode=False):
    n, checksum = payload
    src = source / (uid + ".npz")
    raw = src.read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise IOError("Bad source " + uid)
    offsets, blob = unpack(raw, n)
    data = np.frombuffer(blob, dtype=np.uint8)
    if not (
        (data[offsets[:-1]] == 255).all()
        and (data[offsets[:-1] + 1] == 216).all()
        and (data[offsets[1:] - 2] == 255).all()
        and (data[offsets[1:] - 1] == 217).all()
    ):
        raise ValueError("JPEG boundary check failed for " + uid)
    if decode:
        import cv2

        for lo, hi in zip(offsets[:-1], offsets[1:]):
            image = cv2.imdecode(data[lo:hi], 1)
            if image is None or image.shape != (240, 320, 3):
                raise ValueError("Invalid RGB stream " + uid)
    if target is not None:
        dst = target / src.name
        if dst.exists():
            if digest(dst) != checksum:
                raise IOError("Existing local cache differs from index " + uid)
        else:
            with tempfile.NamedTemporaryFile(dir=target, delete=False) as f:
                f.write(raw)
                name = Path(f.name)
            try:
                if digest(name) != checksum:
                    raise IOError("Staged verification failed " + uid)
                name.replace(dst)
            finally:
                name.unlink(missing_ok=True)
    return len(raw), n


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("recipe", type=Path)
    args.add_argument(
        "--target", type=Path, help="Optional local scratch for a single node"
    )
    args.add_argument("--workers", type=int, default=4)
    args.add_argument(
        "--decode", action="store_true", help="Decode every JPEG during the check"
    )
    opts = args.parse_args()
    root = opts.recipe.resolve().parent
    r = config(opts.recipe)["relight"]
    if not r["enabled"]:
        return
    if opts.decode:
        import cv2

        cv2.setNumThreads(1)
    src = Path(os.environ.get("RT37_RELIGHT_CACHE", root / r["cache"])).resolve()
    manifest = Path(
        os.environ.get("RT37_RELIGHT_INDEX", root / r["manifest"])
    ).resolve()
    rows = load_index(manifest, src)
    dst = opts.target
    if dst is not None:
        dst.mkdir(exist_ok=True, parents=True)
        if dst.resolve() == src:
            raise ValueError("Source and staging folders should be separate")
        need = sum(
            (src / (k + ".npz")).stat().st_size
            for k in rows
            if not (dst / (k + ".npz")).exists()
        )
        if need > shutil.disk_usage(dst).free:
            raise IOError("Insufficient node-local cache capacity")

    def verify(uid):
        return verify_one(src, uid, rows[uid], dst, opts.decode)

    with ThreadPoolExecutor(opts.workers) as pool:
        sizes = list(pool.map(verify, sorted(rows)))
    print(
        "Relighting checked",
        len(rows),
        "episodes",
        sum(i[1] for i in sizes),
        "frames",
        sum(i[0] for i in sizes),
        "bytes. Index",
        digest(manifest),
    )


if __name__ == "__main__":
    main()
