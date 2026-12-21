"""Physical inclusion criteria for offline candidates. Only NumPy is needed here."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import numpy as np

BLOCK = "handover_block"
MUG = "hanging_mug"
TASKS = (BLOCK, MUG)
DEPTHS = (10, 30)
EXPERTS = ("native", "adjusted")
HOLD = 500  # Physics steps, at 250 Hz.
EARLY = 75
CADENCE = 25


@dataclass(frozen=True)
class Case:
    task: str
    episode: int
    seed: int
    drop_mm: int
    expert: str

    def __post_init__(self):
        if (
            self.task not in TASKS
            or self.expert not in EXPERTS
            or self.drop_mm not in DEPTHS
        ):
            raise ValueError("Unsupported task, expert or height")
        if (
            any(type(x) is not int for x in (self.episode, self.seed, self.drop_mm))
            or not 0 <= self.episode < 50
            or self.seed < 0
        ):
            raise ValueError("Expected a Clean training episode and its seed")

    @property
    def uid(self):
        return (
            f"table_{self.task}_{self.expert}_{self.drop_mm}mm__episode{self.episode}"
        )

    @property
    def split(self):
        return "design" if self.episode < 5 else "check"


@contextmanager
def proposal(env, case):
    """Change only the planner's proposals for the duration of the first play_once."""
    if case.expert == "native":
        yield
        return
    if case.task == BLOCK:
        actor = env.box
        old = actor.config
        spec = deepcopy(old)
        points = spec["contact_points_pose"]
        z = [p[2][3] for p in points]
        if (
            len(points) != 8
            or not np.allclose(spec["scale"], [0.03, 0.03, 0.1])
            or not np.allclose(z, [0.7] * 4 + [-0.7] * 4, rtol=0, atol=1e-8)
        ):
            raise ValueError("Unknown block geometry or grasp proposals")
        for i, p in enumerate(points):
            p[2][3] = 0.85 if i < 4 else -0.35  # Local Z is scaled by 100 mm.
        actor.config = spec
        try:
            yield
        finally:
            actor.config = old
    else:
        old = env.middle_pos
        if abs(old[2] - 0.75) > 1e-8:
            raise ValueError("Unknown mug waypoint")
        env.middle_pos = [*old[:2], old[2] - case.drop_mm / 1000, *old[3:]]
        try:
            yield
        finally:
            env.middle_pos = old


def angle(a, b):
    def unit(q):
        norms = np.linalg.norm(q, axis=-1, keepdims=True)
        if (norms < 1e-8).any() or not np.isfinite(norms).all():
            raise ValueError("Invalid rotation")
        return q / norms

    return np.degrees(
        2 * np.arccos(np.clip(abs((unit(a) * unit(b)).sum(axis=-1)), 0, 1))
    )


def sustained(mask, start=0):
    """First contact pattern lasting five consecutive steps (20 ms)."""
    if start < 0 or len(mask) - start < 5:
        return -1
    indices = np.flatnonzero(
        np.convolve(mask[start:].astype(int), np.ones(5, int), "valid") == 5
    )
    return int(indices[0] + start) if indices.size else -1


def transfer(task, bits, z):
    fingers = bits & 15
    support = (bits & 16) != 0
    lifted = ((z - z[0]) > 0.020) & ~support
    left = sustained(lifted & (fingers == 3))
    bridge = sustained(
        lifted & (fingers == 15) if task == BLOCK else support & (fingers == 0), left
    )
    return sustained(lifted & (fingers == 12), bridge) >= 0


def landing(bits, poses, goal):
    """Block bottom relative to support top at the last right-finger contact."""
    last = np.flatnonzero(bits & 12)
    if not last.size:
        return None, None, False
    index = last[-1]
    pos = poses[index]
    q = pos[3:] / np.linalg.norm(pos[3:])
    gap = float(
        1000 * (pos[2] - 0.100 * (1 - 2 * (q[1] ** 2 + q[2] ** 2)) - goal[2] - 0.005)
    )
    contact = np.flatnonzero(bits[index:] & 32)
    wait = int(contact[0] * 4) if contact.size else -1
    return gap, wait, abs(gap) <= 2 and 0 <= wait <= 4


def stable(poses):
    tail = poses[-CADENCE:]
    drift = np.linalg.norm(tail[:, :3] - tail[-1, :3], axis=1).max()
    rotation = angle(tail[:, 3:], tail[-1, 3:]).max()
    return bool(drift <= 0.005 and rotation <= 10)


def screen(
    task,
    end,
    checks,
    code,
    poses,
    collisions,
    goal,
    *,
    plan_ok,
    labels_ok=True,
    joints_ok=True,
    repeated=True,
):
    """Score the native end, 300 ms and full hold. Never infer success from the last pose alone."""
    code = np.asarray(code)
    poses = np.asarray(poses, dtype=float)
    collisions = np.asarray(collisions)
    stop = end["tick"]
    if (
        task not in TASKS
        or stop < 0
        or [s["t"] for s in checks] != list(range(CADENCE, HOLD + 1, CADENCE))
    ):
        raise ValueError("Invalid task, end tick or hold observations")
    n = stop + 1 + HOLD
    if (
        code.shape != (n,)
        or not np.issubdtype(code.dtype, np.integer)
        or np.any((code < 0) | (code >= 64))
        or poses.shape != (n, 7)
        or not np.isfinite(poses).all()
        or collisions.shape != (n,)
        or not np.isfinite(collisions).all()
    ):
        raise ValueError("Incomplete or invalid physics trace")
    for state in [end, *checks]:
        x, y, z = state["delta_mm"]
        xy = max(abs(x), abs(y))
        expected = state["right_open"] and (
            xy < 20 and z > 0 if task == MUG else xy < 30 and abs(z) < 10
        )
        if not np.isfinite([x, y, z]).all() or bool(expected) != state["native"]:
            raise ValueError(
                "RoboTwin check_success differs from the recorded task geometry"
            )
    hold = code[-HOLD:]
    first = hold[:EARLY]
    early = checks[EARLY // CADENCE - 1]
    late = checks[-1]
    released = bool(
        not (first[-15:] & 15).any() and (first & 32).any() and early["right_open"]
    )
    late_ok = bool(
        (hold[-CADENCE:] & 32).any()
        and not (hold[-15:] & 15).any()
        and late["right_open"]
        and stable(poses)
    )
    gap, wait, placed = None, None, True
    if task == BLOCK:
        gap, wait, placed = landing(code[: stop + 1 + EARLY], poses, goal)
    flags = {
        "plan": plan_ok,
        "grasp_transfer": transfer(task, code[: stop + 1], poses[: stop + 1, 2]),
        "native": end["native"],
        "native_hold": early["native"],
        "support_free": released,
        "early_stable": stable(poses[stop + 1 : stop + 1 + EARLY]),
        "joint_limits": joints_ok,
        "action_range": labels_ok,
        "replay": repeated,
        "late_native": all(q["native"] for q in checks[2:]),
        "late_stable": late_ok,
        "placement": placed,
        "no_collisions": not collisions.any(),
        "free_hold": not (hold & 15).any(),
    }
    return {
        "passed": all(flags.values()),
        "reason": next((k for k, v in flags.items() if not v), "pass"),
        "checks": {k: bool(v) for k, v in flags.items()},
        "holding_finger_steps": int(np.count_nonzero(hold & 15)),
        "holding_support_steps": int(np.count_nonzero(hold & 32)),
        "gap_mm": gap,
        "support_wait_ms": wait,
    }
