"""Training-only RGBRows wrapper. Never alters the wrapped object or its action/prompt sampler.

    from rt37_visual.dataset import VisualRows
    ds = VisualRows(RGBRows(cfg), "/project/all_visual.yaml")

Keep the original 16-rank DrawSampler. The optional local JPEG cache directory can be
set with RT37_RELIGHT_CACHE. See rt37_visual.stage for node-local staging and preflight.
"""

import hashlib
import json
import os
from copy import copy, deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .light_format import CAMERAS, LIMITS, METRICS, VERSION, digest, lamps, unpack
from .ops import VisualOps, geometry


def load_index(path, folder, *, check_files=True):
    from rt37_cos10.stage import samples

    x = json.loads(Path(path).read_text(encoding="utf8"))
    if (
        x["version"] != VERSION
        or x.get("test", False) is not False
        or x["limits"] != list(LIMITS)
        or x["metrics"] != list(METRICS)
    ):
        raise ValueError("Incompatible relighting cache format")
    records = x["episodes"]
    valid = {}
    if len(records) != 2500:
        raise ValueError("Incomplete Clean source index")
    for r in samples():
        uid = r["episode_uid"]
        p = records[uid]
        if (
            p["sha256"] != r["sha256"]
            or p["n"] != r["episode_length"]
            or p["task"] != r["task_name"]
            or p["uid"] != uid
            or p["version"] != VERSION
            or uid != p["task"] + "__episode" + str(p["i"])
            or not isinstance(p["reasons"], list)
            or bool(p["reasons"]) == bool(p["payload"])
            or "error" in p
            or (not p["payload"] and (p["bytes"] != 0 or p["payload"] != ""))
        ):
            raise ValueError("Relight manifest has stale or inconsistent source " + uid)
        if p["payload"]:
            peak = np.asarray(p["top"], dtype=np.float64)
            mean = np.asarray(p["mean"], dtype=np.float64)
            if (
                p["success"] is not True
                or p["consumed"] is not True
                or peak.shape != (len(METRICS),)
                or mean.shape != peak.shape
                or not np.isfinite(peak).all()
                or not np.isfinite(mean).all()
                or np.any(mean < 0)
                or np.any(mean > peak + 1e-10)
                or np.any(peak[:-1] > LIMITS)
                or mean[-1] < 0.25
                or not np.array_equal(p["grey"], lamps(uid)[:, 0])
                or len(bytes.fromhex(p["joints"])) != 32
                or len(bytes.fromhex(p["payload"])) != 32
                or p["bytes"] <= 0
            ):
                raise ValueError("Bad payload entry " + uid)
            if check_files and (folder / (uid + ".npz")).stat().st_size != p["bytes"]:
                raise IOError("Incomplete cached JPEG file " + uid)
            valid[uid] = (p["n"], p["payload"])
    if not valid:
        raise ValueError("Empty relight cache")
    return valid


@lru_cache(4)
def stream(path, n, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise IOError("Relighting checksum mismatch " + str(path))
    return unpack(raw, n)


def relit_frames(path, n, expected, t):
    from openwam.dataloader.robotwin import RoboTwinDataset
    from openwam.dataloader.transforms.multiview import assemble_multiview_layout

    if not 0 <= t < n - 1:
        raise ValueError("Invalid window for relighting")
    offset, data = stream(path, n, expected)
    r = object.__new__(RoboTwinDataset)
    frames = {}
    ans = []
    for k in range(0, 33, 4):
        f = min(t + k, n - 1)
        if f not in frames:
            views = {}
            for j, name in enumerate(CAMERAS):
                a, b = offset[f * 3 + j : f * 3 + j + 2]
                im = r._decode_jpeg(data[a:b])
                if im.size != (320, 240):
                    raise ValueError("Bad relit source shape")
                views[name] = im
            frames[f] = np.asarray(assemble_multiview_layout(views, CAMERAS, 384, 320))
        ans.append(frames[f])
    return np.stack(ans)


class _PerDraw:
    def __init__(self, ops, key, variant, approve):
        self.ops, self.key, self.variant, self.approve = ops, key, variant, approve

    def apply(self, item):
        if len(item["video"]) != 9:
            raise ValueError("Expected a nine-frame training clip")
        x = (
            np.stack(item["video"])
            if self.variant is None
            else relit_frames(*self.variant)
        )
        video = self.ops(
            torch.from_numpy(x), *self.key, training=True, head_approved=self.approve
        )
        return dict(item, video=video.numpy())


class VisualRows(torch.utils.data.Dataset):
    """Retain native sampler keys, actions, RGB layout, frame padding, and prompt RNG."""

    def __init__(self, rows, recipe, *, root=None):
        self.ops = VisualOps(recipe)
        a = self.ops.a
        if (
            rows.preencoded
            or rows.seed != a["seed"]
            or not hasattr(rows.transform, "apply")
        ):
            raise ValueError("Expected native per-draw RGBRows and matching seed")
        self.rows = rows
        self.table, self.preencoded, self.seed = rows.table, rows.preencoded, rows.seed
        self.lights = {}
        self.manifest_sha256 = None
        if a["relight"]["enabled"]:
            if root is None:
                if not isinstance(recipe, (str, Path)):
                    raise ValueError(
                        "Supply root for an in-memory recipe with lighting"
                    )
                root = Path(recipe).resolve().parent
            manifest = Path(
                os.environ.get(
                    "RT37_RELIGHT_INDEX", Path(root) / a["relight"]["manifest"]
                )
            ).resolve()
            self.cache = Path(
                os.environ.get("RT37_RELIGHT_CACHE", Path(root) / a["relight"]["cache"])
            ).resolve()
            self.lights = load_index(manifest, self.cache)
            self.manifest_sha256 = digest(manifest)

    @property
    def folder(self):
        return self.rows.folder

    @property
    def augmentation_info(self):
        return dict(
            settings=deepcopy(self.ops.a),
            accepted_lighting_episodes=len(self.lights),
            light_index_sha256=self.manifest_sha256,
            reader="VisualRows",
        )

    def __len__(self):
        return len(self.rows)

    def metadata(self, key):
        i, draw = key
        on = self.ops.selected(i, draw)
        want = self.ops.request_light(i, draw)
        head = geometry(self.ops.a, i, draw, "cam_high") if on else None
        candidate = None
        features = None
        reason = "identity"
        if want or head is not None:
            row = self.table.slice(int(i), 1).to_pylist()[0]
            uid = row["episode_uid"]
            if want and uid in self.lights:
                n, checksum = self.lights[uid]
                candidate = (self.cache / (uid + ".npz"), n, checksum, int(row["t"]))
            if head is not None:
                from .guidance import remap

                features, reason = remap(row, head)
        return on, want, candidate, features, reason

    def __getitem__(self, key):
        _, _, light, features, _ = self.metadata(key)
        local = copy(self.rows)
        local.transform = _PerDraw(self.ops, key, light, features is not None)
        sample = local[key]
        if features:
            sample.update({k: torch.from_numpy(v) for k, v in features.items()})
        return sample
