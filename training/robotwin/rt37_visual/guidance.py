"""Optional head-camera experiment. Coordinate convention is pixel centres.
Rebuild sparse paths, reference masks and future supervision with V3.7 helpers.
Only issued plans and input masks can veto the head warp. The other cameras keep their draws.
"""

import cv2
import numpy as np

from .ops import grid, native_matrix, resized


def move(x, mat):
    return x @ mat[:2, :2].T + mat[:2, 2]


def inside(x):
    return ((x >= -0.5) & (x < [319.5, 255.5])).all(-1)


class SideView:
    def __init__(self, sc, seq, matrix):
        from build37 import center_curves

        self.sc = sc
        self.F = matrix
        self.n = sc.n
        self.labels = sc.labels
        mat = resized(matrix, 256, 320)
        self.xy = {k: move(v, mat) for k, v in sc.xy.items()}
        self.pv = sc.pv
        self.visible = {k: sc.visible[k] & inside(v) for k, v in self.xy.items()}
        self.pm = center_curves(self.xy, seq)

    def mask(self, key, t):
        m = self.sc.mask(key, t)
        if m is None:
            return None
        return cv2.warpPerspective(
            m,
            self.F,
            (320, 240),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )

    def segment_mask(self, s, t):
        return self.mask(s["reference"], t)


def keep_cells(params):
    """Exclude cells with missing source support in the native mask or resampled head tile."""
    native = cv2.warpPerspective(
        np.ones((240, 320), "f"),
        np.linalg.inv(native_matrix(params)),
        (320, 240),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    # Include bilinear support of the actual training warp at the boundaries.
    g = grid(params, 256, 320).numpy()
    full = (
        (np.abs(g) <= [1 - 1 / 320, 1 - 1 / 256])
        .all(-1)
        .reshape(32, 8, 40, 8)
        .all((1, 3))
    )
    return (cv2.resize(native, (40, 32), interpolation=cv2.INTER_AREA) > 0.99999) & full


def remap(row, params, original=None):
    from rt37_cos10.data import side, spatial
    from v36_dataset import issued

    if params is None:
        return None, "identity"
    if row["quality"] in ("Conflict", "NoGuidance"):
        return {}, "no_plan"
    sc, seq = side(row["episode_uid"])
    if original is None:
        original = spatial(row, sc, seq)
    F = np.linalg.inv(native_matrix(params))
    mapped = SideView(sc, seq, F)
    # Check only supervision already sent as guidance to the policy.
    x = original["entity_paths"][original["point_present"]]
    if np.any(inside(x) & ~inside(move(x, resized(F, 256, 320)))):
        return None, "edge_vertex"
    for a, segments in zip(("left", "right"), issued(row, seq)):
        for s in segments:
            if s["reference"] and row[a + "_reference_present"]:
                rf = (
                    s["reference_frame"]
                    if s["source"] == "grasp_center"
                    else row[a + "_issue"]
                )
                assert rf <= row["t"]
                initial = sc.mask(s["reference"], rf)
                alt = mapped.mask(s["reference"], rf)
                if not initial.any():
                    raise ValueError("Empty original reference")
                if np.count_nonzero(alt) < 0.9 * np.count_nonzero(initial):
                    return None, "edge_reference"
    v = spatial(row, mapped, seq)
    if np.any(v["entity_present"] & ~(v["entity_plans"] > 0).any((-1, -2))):
        return None, "edge_plan"
    for k in (
        "entity_types",
        "reference_ids",
        "reference_present",
        "entity_present",
        "plan_present",
    ):
        if not np.array_equal(original[k], v[k]):
            raise ValueError("Changed label identity " + k)
    restrict_targets(v, original, params)
    return v, "mapped"


def restrict_targets(v, original, params):
    valid = v["future_gpm_valid"]
    y = v["future_gpm_target"]
    # An off-screen suffix of an extended path can cross the crop boundary after rotation.
    # Keep the original loss eligibility even when the new raster contains positive pixels.
    valid &= original["future_gpm_valid"]
    valid[..., :32, :] &= keep_cells(params)
    # If a target left the reliable image, suppress that loss slot and never train on an empty negative.
    valid &= ((y > 0) & valid).any((-1, -2), keepdims=True)
    y[~valid] = 0
    if not (np.isfinite(y).all() and not valid[..., 32:, :].any()):
        raise ValueError("Bad transformed supervision")
