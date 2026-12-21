"""Per-draw, CPU float32 training transforms for RoboTwin's RGB layout.
The fixed draw order matches CloudRobo-WM. Warp parameters use independent streams.
No state from a previous call and no statistics from the future frames.
"""

import hashlib
import json
import math
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

VIEWS = {
    "cam_high": (slice(0, 256), slice(None)),
    "cam_left_wrist": (slice(256, 384), slice(0, 160)),
    "cam_right_wrist": (slice(256, 384), slice(160, 320)),
}


def _rng(seed, index, draw, stream):
    key = json.dumps(
        [seed, int(index), int(draw), stream], separators=(",", ":")
    ).encode()
    return np.random.default_rng(
        int.from_bytes(hashlib.sha256(key).digest()[:16], "little")
    )


def _blur(x, width, sigma):
    r = width // 2
    axis = torch.arange(-r, r + 1, dtype=x.dtype)
    w = torch.exp(-axis.square() / (2 * sigma**2))
    w.div_(w.sum())
    w = w.view(1, 1, 1, -1).expand(3, 1, 1, width)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), w, groups=3)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), w.transpose(-1, -2), groups=3)
    return x.clamp_(0, 1)


def _switch(cfg, keys):
    if (
        not isinstance(cfg, dict)
        or set(cfg) != set(keys.split()) | {"enabled"}
        or type(cfg["enabled"]) is not bool
    ):
        raise ValueError("Expected boolean enabled and fields " + keys)
    for k, v in cfg.items():
        if k.endswith("probability") and (
            type(v) not in (int, float) or not 0 <= v <= 1
        ):
            raise ValueError("Bad probability " + k)


def _bounds(r, lo, hi):
    if (
        not isinstance(r, list)
        or len(r) != 2
        or not all(type(x) in (float, int) for x in r)
        or not lo <= r[0] <= r[1] <= hi
    ):
        raise ValueError(f"Bad parameter interval {r}")


def validate(a):
    need = "version seed training_only replace_color_jitter window_probability frame_offsets photometric noise blur adain fft wrist head relight space_aug horizontal_flip"
    if (
        not isinstance(a, dict)
        or set(a) != set(need.split())
        or a["version"] != "rt37-visual-1"
    ):
        raise ValueError("Expected the complete rt37-visual-1 configuration")
    if (
        a["training_only"] is not True
        or a["replace_color_jitter"] is not True
        or a["horizontal_flip"] is not False
        or a["space_aug"] != {"enabled": False}
        or type(a["seed"]) is not int
        or a["frame_offsets"] != list(range(0, 33, 4))
        or type(a["window_probability"]) not in (int, float)
        or not 0 <= a["window_probability"] <= 1
    ):
        raise ValueError("Unsupported training input, seed or transform")
    _switch(a["space_aug"], "")
    p = a["photometric"]
    _switch(
        p,
        "brightness contrast saturation hue_degrees gamma exposure_stops red_blue_gain",
    )
    for k in ["brightness", "contrast", "saturation", "gamma", "red_blue_gain"]:
        _bounds(p[k], 0.01, 4)
    _bounds(p["hue_degrees"], -180, 180)
    _bounds(p["exposure_stops"], -4, 4)
    _switch(a["noise"], "sigma")
    if (
        type(a["noise"]["sigma"]) not in (float, int)
        or not 0 <= a["noise"]["sigma"] <= 1
    ):
        raise ValueError("Bad noise scale")
    b = a["blur"]
    _switch(b, "probability kernel sigma")
    _bounds(b["sigma"], 0.0001, 100)
    if (
        type(b["kernel"]) is not int
        or not 1 <= b["kernel"] < 256
        or b["kernel"] % 2 == 0
    ):
        raise ValueError("A small odd kernel is required for reflection")
    s = a["adain"]
    _switch(s, "probability target_mean target_std blend")
    for k in ["target_mean", "target_std", "blend"]:
        _bounds(s[k], 0, 1)
    f = a["fft"]
    _switch(f, "probability amplitude shared_rgb fixed_dc")
    _bounds(f["amplitude"], 0.00001, 5.0)
    if any(type(f[k]) is not bool for k in ("shared_rgb", "fixed_dc")):
        raise ValueError("Expected boolean FFT options")
    for cam in ("head", "wrist"):
        g = a[cam]
        _switch(
            g,
            "crop_probability rotation_probability crop_linear_scale rotation_degrees",
        )
        _bounds(g["crop_linear_scale"], 0.5, 1.0)
        _bounds(g["rotation_degrees"], -30, 30)
    _switch(a["relight"], "probability manifest cache")
    for k in ("manifest", "cache"):
        if not isinstance(a["relight"][k], str) or not a["relight"][k]:
            raise ValueError("The relight " + k + " path is required")


def config(recipe):
    if isinstance(recipe, (str, Path)):
        p = Path(recipe)
        recipe = yaml.safe_load(p.read_text(encoding="utf8"))
    a = deepcopy(recipe)
    validate(a)
    return a


def sample(a, index, draw, view):
    p, b, s, f = (a[k] for k in ("photometric", "blur", "adain", "fft"))
    g = _rng(a["seed"], index, draw, view)
    out = {
        k: float(g.uniform(*p[k]))
        for k in (
            "brightness",
            "contrast",
            "saturation",
            "hue_degrees",
            "gamma",
            "exposure_stops",
        )
    }
    out["blur_sigma"] = float(g.uniform(*b["sigma"]))
    out["adain_blend"] = float(g.uniform(*s["blend"]))
    out["red_blue_gain"] = g.uniform(*p["red_blue_gain"], size=2).tolist()
    for k in ("target_mean", "target_std"):
        out["adain_" + k] = g.uniform(*s[k], size=3).tolist()
    for k in ("blur", "adain", "fft"):
        out[k] = bool(g.random() < a[k]["probability"] and a[k]["enabled"])
    out["noise_seed"] = int(g.integers(0, 2**63))
    out["fft_seed"] = int(g.integers(0, 2**63))
    return out


def geometry(a, index, draw, view):
    cfg = a["head" if view == "cam_high" else "wrist"]
    if not cfg["enabled"]:
        return None
    g = _rng(a["seed"], index, draw, view + "/geometry")
    crop = g.random() < cfg["crop_probability"]
    rotate = g.random() < cfg["rotation_probability"]
    scale = g.uniform(*cfg["crop_linear_scale"]) if crop else 1.0
    angle = g.uniform(*cfg["rotation_degrees"]) if rotate else 0.0
    offsets = g.uniform(-1, 1, 2) if crop else [0.0, 0.0]
    if scale == 1 and angle == 0:
        return None
    return (float(scale), float(angle), float(offsets[0]), float(offsets[1]))


def native_matrix(params):
    """Map output pixels to source pixels, centred at native pixel (159.5,119.5)."""
    if params is None:
        return np.eye(3)
    scale, degrees, x, y = params
    theta = math.radians(degrees)
    c, s = math.cos(theta), math.sin(theta)
    center = np.array([159.5, 119.5])
    mat = np.eye(3)
    mat[:2, :2] = scale * np.array([[c, -s], [s, c]])
    mat[:2, 2] = center + np.array([x, y]) * (1 - scale) * center - mat[:2, :2] @ center
    return mat


def resized(mat, h, w):
    """Conjugate the affine map by the true, non-square camera resize with half-pixel centres."""
    sx, sy = w / 320, h / 240
    S = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]])
    return S @ mat @ np.linalg.inv(S)


@lru_cache(3)
def _pixels(h, w):
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    return torch.stack([x, y, torch.ones_like(x)], dim=-1).float()


def grid(params, h, w):
    m = torch.tensor(resized(native_matrix(params), h, w)[:2], dtype=torch.float32)
    pts = _pixels(h, w) @ m.T
    return (pts + 0.5) * pts.new_tensor([2 / w, 2 / h]) - 1


def warp(x, params):
    """Use the Noe bilinear/zero-padding convention on each independent training sensor tile."""
    if params is None:
        return x
    g = grid(params, *x.shape[-2:])
    # Maintain the same physical memory order for statistics on a one- or nine-frame input.
    return F.grid_sample(
        x,
        g[None].expand(len(x), -1, -1, -1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).clamp_(0, 1)


@lru_cache(4)
def _pairs(h, w):
    y, x = np.indices((h, w // 2 + 1))
    return np.minimum(y * w + x, (-y % h) * w + (-x % w))


def factors(cfg, h, w, seed):
    """Match the first reference channel for shared RGB. Preserve conjugate pairs on kx=0 and W/2."""
    count = 1 if cfg["shared_rgb"] else 3
    sample = np.random.default_rng(seed).uniform(*cfg["amplitude"], size=(count, h * w))
    gain = sample[:, _pairs(h, w)].astype("f")
    if cfg["fixed_dc"]:
        gain[:, 0, 0] = 1.0
    return torch.from_numpy(gain).contiguous()


def spectrum(x, cfg, seed):
    h, w = x.shape[-2:]
    gain = factors(cfg, h, w, seed)[None]

    # Stable rounding at the uint8 boundary, including repeated tail frames.
    def frame(y):
        z = torch.fft.rfft2(y.float(), dim=(-2, -1))
        return torch.fft.irfft2(z * gain, s=(h, w), dim=(-2, -1))

    return torch.cat([frame(y) for y in x.split(1)]).clamp_(0, 1)


def hue(x, degrees):
    if degrees == 0:
        return x
    high, which = x.max(1)
    low = x.amin(1)
    delta = high - low
    r, g, b = x.unbind(1)
    div = delta.clamp_min(1.0e-8)
    h = torch.where(
        which == 0,
        (g - b) / div,
        torch.where(which == 1, (b - r) / div + 2, (r - g) / div + 4),
    )
    h = ((h / 6 + degrees / 360) % 1) * 6
    sector = torch.floor(h).long() % 6
    frac = h - torch.floor(h)
    sat = torch.where(high > 0, delta / high.clamp_min(1.0e-8), 0.0)
    p = high * (1 - sat)
    q = high * (1 - frac * sat)
    v = high * (1 - (1 - frac) * sat)

    def pick(values):
        return torch.stack(values, 1).gather(1, sector[:, None]).squeeze(1)

    return torch.stack(
        [
            pick((high, q, p, p, v, high)),
            pick((v, high, high, q, p, p)),
            pick((p, p, v, high, high, q)),
        ],
        1,
    )


def appearance(x, a, r):
    if a["photometric"]["enabled"]:
        luma = x.new_tensor([0.2989, 0.587, 0.114]).view(1, 3, 1, 1)
        x = (x * r["brightness"]).clamp_(0, 1)
        anchor = (x[:1] * luma).sum(1, keepdim=True).mean()
        x = (r["contrast"] * x + (1 - r["contrast"]) * anchor).clamp_(0, 1)
        gray = (x * luma).sum(1, keepdim=True)
        x = (r["saturation"] * x + (1 - r["saturation"]) * gray).clamp_(0, 1)
        x = hue(x, r["hue_degrees"]).clamp_(0, 1)
        x.pow_(r["gamma"]).clamp_(0, 1).mul_(2 ** r["exposure_stops"]).clamp_(0, 1)
        red, blue = r["red_blue_gain"]
        if red != 1.0 or blue != 1.0:
            x.mul_(x.new_tensor([red, 1, blue]).view(1, 3, 1, 1)).clamp_(0, 1)
    if r["blur"]:
        x = _blur(x, a["blur"]["kernel"], r["blur_sigma"])
    if a["noise"]["enabled"] and a["noise"]["sigma"]:
        noise = np.random.default_rng(r["noise_seed"]).normal(
            0, a["noise"]["sigma"], size=x.shape[1:]
        )
        x.add_(torch.from_numpy(noise.astype("f"))[None]).clamp_(0, 1)
    if r["adain"]:
        ref = x[:1]
        mu = ref.mean((0, 2, 3), keepdim=True)
        std = ref.std((0, 2, 3), keepdim=True, correction=0).clamp_min(1.0e-6)
        tmu = x.new_tensor(r["adain_target_mean"]).view(1, 3, 1, 1)
        tsd = x.new_tensor(r["adain_target_std"]).view(1, 3, 1, 1)
        alpha = r["adain_blend"]
        x = ((1 - alpha) * x + alpha * ((x - mu) / std * tsd + tmu)).clamp_(0, 1)
    return spectrum(x, a["fft"], r["fft_seed"]) if r["fft"] else x


class VisualOps:
    def __init__(self, recipe):
        self.a = config(recipe)
        self.enabled = any(
            self.a[k]["enabled"]
            for k in (
                "photometric",
                "noise",
                "blur",
                "adain",
                "fft",
                "wrist",
                "head",
                "relight",
            )
        )

    def selected(self, index, draw):
        a = self.a
        return bool(
            self.enabled
            and _rng(a["seed"], index, draw, "sample").random()
            < a["window_probability"]
        )

    def request_light(self, index, draw):
        r = self.a["relight"]
        return bool(
            r["enabled"]
            and self.selected(index, draw)
            and _rng(self.a["seed"], index, draw, "relight").random() < r["probability"]
        )

    def __call__(self, clip, index, draw, *, training, head_approved=None):
        if not training:
            return clip
        if (
            clip.dtype != torch.uint8
            or clip.device.type != "cpu"
            or clip.ndim != 4
            or clip.shape[1:] != (384, 320, 3)
            or not 1 <= len(clip) <= 9
        ):
            raise ValueError("Expected CPU RGB uint8 [T,384,320,3], T=1..9")
        if not self.selected(index, draw):
            return clip
        if self.a["head"]["enabled"] and type(head_approved) is not bool:
            raise ValueError(
                "Head transforms require synchronized labels via VisualRows"
            )
        out = torch.empty_like(clip)
        for view, (ys, xs) in VIEWS.items():
            params = (
                geometry(self.a, index, draw, view)
                if view != "cam_high" or head_approved
                else None
            )
            x = clip[:, ys, xs].permute(0, 3, 1, 2).float().div_(255.0)
            z = appearance(warp(x, params), self.a, sample(self.a, index, draw, view))
            out[:, ys, xs] = z.mul_(255).round_().to(torch.uint8).permute(0, 2, 3, 1)
        return out
