"""CPU-only regression tests for the offline RoboTwin table-height protocol."""

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training/robotwin"))
from rt37_table_drop.protocol import BLOCK, MUG, Case, proposal, screen
from rt37_table_drop.report import counts


class TableTests(unittest.TestCase):
    def test_counts(self):
        data = counts()
        self.assertEqual(data[BLOCK, 10, "adjusted"], [45, 43, 0, 17, 42])
        self.assertEqual(data[BLOCK, 30, "adjusted"], [45, 43, 0, 8, 43])
        self.assertEqual(sum(x[1] for x in data.values()), 100)
        self.assertEqual(sum(x[-1] for x in data.values()), 85)

    def test_reversible(self):
        points = np.repeat(np.eye(4)[None], 8, axis=0)
        points[:, 2, 3] = [0.7] * 4 + [-0.7] * 4
        old = dict(scale=[0.03, 0.03, 0.1], contact_points_pose=points)
        env = SimpleNamespace(box=SimpleNamespace(config=old), middle_pos=[0, 0, 0.75])
        with self.assertRaises(RuntimeError):
            with proposal(env, Case(BLOCK, 5, 5, 30, "adjusted")):
                self.assertEqual(env.box.config["contact_points_pose"][4, 2, 3], -0.35)
                raise RuntimeError
        self.assertIs(env.box.config, old)
        with proposal(env, Case(MUG, 7, 9, 10, "adjusted")):
            self.assertEqual(env.middle_pos[2], 0.74)
        self.assertEqual(env.middle_pos[2], 0.75)
        with self.assertRaises(ValueError):
            Case(BLOCK, 5, 5, 50, "native")

    def test_hold_and_placement(self):
        n = 521
        code = np.full(n, 32, dtype="u1")
        code[:21] = [0] + [3] * 5 + [15] * 5 + [12] * 9 + [44]
        poses = np.zeros((n, 7))
        poses[:, 3] = 1
        poses[1:, 2] = 0.105
        end = dict(tick=20, native=True, right_open=True, delta_mm=[0, 0, 0])
        checks = [dict(end, t=i) for i in range(25, 501, 25)]
        args = (BLOCK, end, checks, code, poses, np.zeros(n), [0, 0, 0])

        def score(**kw):
            return screen(*args, plan_ok=True, **kw)

        self.assertTrue(score()["passed"])
        for guard in ["labels_ok", "repeated", "joints_ok"]:
            self.assertFalse(score(**{guard: False})["passed"])
        code[320] |= 4
        self.assertEqual(score()["reason"], "free_hold")
        code[320] = 32
        poses[20, 2] += 0.003
        self.assertEqual(score()["reason"], "placement")
        checks.pop()
        with self.assertRaises(ValueError):
            score()


if __name__ == "__main__":
    unittest.main()
