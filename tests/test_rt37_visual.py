"""CPU tests for RoboTwin V3.7 visual recipes. No simulator, model, training data or GPU."""

import io
import json
import os
import random
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "training/robotwin"
sys.path.insert(0, str(ROOT))
from rt37_visual import dataset, exposure, guidance, ops, relight, stage, windows  # noqa: E402
from rt37_visual import light_format as light  # noqa: E402

RECIPES = ROOT / "rt37_visual"
MODULES = ("photometric", "noise", "blur", "adain", "fft", "wrist", "head", "relight")


def recipe(*enabled):
    a = ops.config(RECIPES / "all_visual.yaml")
    a["window_probability"] = 1.0
    for name in MODULES:
        a[name]["enabled"] = name in enabled
        if "probability" in a[name]:
            a[name]["probability"] = 1.0
    for name in ("head", "wrist"):
        a[name].update(crop_probability=1.0, rotation_probability=1.0)
    return a


class TransformTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        rng = np.random.default_rng(603)
        cls.video = torch.from_numpy(
            rng.integers(0, 256, size=(9, 384, 320, 3), dtype="u1")
        )
        cls.video[-2:] = cls.video[-3]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_recipes(self):
        for name, enabled in (
            ("online", 6),
            ("all", 7),
            ("extended", 8),
            ("stress", 8),
        ):
            a = ops.config(RECIPES / (name + "_visual.yaml"))
            self.assertEqual(sum(a[k]["enabled"] for k in MODULES), enabled)
            self.assertTrue(a["replace_color_jitter"] and a["training_only"])
            self.assertEqual(a["head"]["enabled"], name in ("extended", "stress"))
            self.assertEqual(a["relight"]["enabled"], name != "online")
            self.assertFalse(a["space_aug"]["enabled"] or a["horizontal_flip"])
        with self.assertRaises(ValueError):
            ops.VisualOps(recipe("head"))(self.video, 7, 2, training=True)
        for section, key, wrong in [
            (None, "training_only", False),
            (None, "frame_offsets", [0, 1]),
            (None, "replace_color_jitter", False),
            (None, "horizontal_flip", True),
            ("space_aug", "enabled", True),
            ("wrist", "crop_linear_scale", [0.0, 1.0]),
            ("photometric", "hue_degrees", [36.0, -36.0]),
            ("blur", "kernel", 4),
            ("noise", "sigma", float("nan")),
            ("fft", "probability", 1.1),
            ("fft", "amplitude", [-1.0, 1.0]),
            ("adain", "enabled", 1),
        ]:
            a = recipe()
            (a[section] if section else a)[key] = wrong
            with self.subTest(key=key), self.assertRaises(ValueError):
                ops.VisualOps(a)

    def test_exposure_counts_by_draw_and_eligibility(self):
        op = ops.VisualOps(recipe(*MODULES))
        indices = np.arange(20) % 4
        flags = exposure.switches((op, 50, indices))
        # Switching cameras or drawing both wrists still counts as one window.
        self.assertTrue(flags.all())
        eligible = indices != 0
        report = exposure.counts(op, flags, eligible)
        self.assertEqual(report["light"], 15)
        self.assertEqual(report["all_seven"], 15)
        self.assertEqual(report["fallback_light"], 5)
        self.assertEqual(report["head_requested"], 20)
        op = ops.VisualOps(RECIPES / "all_visual.yaml")
        full = exposure.switches((op, 92, indices))
        restart = exposure.switches((op, 99, indices[7:]))
        np.testing.assert_array_equal(full[7:], restart)
        self.assertFalse(full[:, 7].any())
        self.assertFalse(full[~full[:, 0]].any())
        for j, i in enumerate(indices):
            self.assertEqual(bool(full[j, 1]), op.request_light(i, 92 + j))
        with self.assertRaises(ValueError):
            exposure.counts(op, full, eligible[:-1])

    def test_independent_switches_and_causal_statistics(self):
        x = self.video
        saved = x.clone()
        py = random.getstate()
        cpu = torch.get_rng_state()
        old = np.random.get_state()
        for names in [(), *((k,) for k in MODULES[:-1]), MODULES[:-1]]:
            a = recipe(*names)
            op = ops.VisualOps(a)

            def apply(v, draw=19):
                return op(v, 11, draw, training=True, head_approved=True)

            y = apply(x)
            with self.subTest(names=names):
                self.assertIs(op(x, 11, 19, training=False), x)
                self.assertEqual(y.dtype, torch.uint8)
                self.assertEqual(y.shape, x.shape)
                self.assertEqual(torch.equal(y, x), not names)
                self.assertTrue(torch.equal(y, apply(x)))
                self.assertTrue(torch.equal(y[:1], apply(x[:1])))
                alt = x.clone()
                alt[1:] = 255 - alt[1:]
                self.assertTrue(torch.equal(y[0], apply(alt)[0]))
                self.assertTrue(torch.equal(y[-1], y[-3]))
                if names:
                    self.assertFalse(torch.equal(y, apply(x, 20)))
                if names == ("wrist",):
                    self.assertTrue(torch.equal(y[:, :256], x[:, :256]))
                if names == ("head",):
                    self.assertTrue(torch.equal(y[:, 256:], x[:, 256:]))
        self.assertTrue(torch.equal(saved, x))
        self.assertEqual(random.getstate(), py)
        self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
        self.assertEqual(old[2:], np.random.get_state()[2:])
        np.testing.assert_array_equal(old[1], np.random.get_state()[1])

    def test_sensor_isolation_and_gate_selection(self):
        a = recipe(*MODULES[:-2])
        op = ops.VisualOps(a)
        y = op(self.video, 17, 42, training=True)
        x = self.video.clone()
        x[:, 256:, :160] = 0
        z = op(x, 17, 42, training=True)
        self.assertTrue(torch.equal(y[:, :256], z[:, :256]))
        self.assertTrue(torch.equal(y[:, 256:, 160:], z[:, 256:, 160:]))
        self.assertFalse(torch.equal(y[:, 256:, :160], z[:, 256:, :160]))
        p = ops.sample(a, 17, 42, "cam_high")
        a["adain"]["enabled"] = False
        q = ops.sample(a, 17, 42, "cam_high")
        self.assertTrue(p.pop("adain"))
        self.assertFalse(q.pop("adain"))
        self.assertEqual(p, q)
        a["window_probability"] = 0.0
        self.assertIs(ops.VisualOps(a)(x, 17, 42, training=True), x)

    def test_fft_conjugacy_and_dc(self):
        cfg = recipe("fft")["fft"]
        for h, w in [(128, 160), (256, 320), (31, 29)]:
            g = ops.factors(cfg, h, w, 901)
            self.assertEqual(g.shape, (1, h, w // 2 + 1))
            self.assertEqual(g[0, 0, 0].item(), 1.0)
            self.assertTrue(torch.all((g >= 0.75) & (g <= 1.25)))
            rows = (-torch.arange(h)) % h
            for j in [0, w // 2] if w % 2 == 0 else [0]:
                self.assertTrue(torch.equal(g[:, :, j], g[:, rows, j]))
            v = self.video[:1, :h, :w].permute(0, 3, 1, 2).float() / 255.0
            # Rebuild both halves explicitly and compare a full complex transform.
            rest = g[:, rows, 1 : ((w - 1) // 2 + 1)].flip(-1)
            z = torch.fft.ifft2(torch.fft.fft2(v) * torch.cat([g, rest], -1))
            self.assertLess(z.imag.abs().max().item(), 2e-6)
            torch.testing.assert_close(
                z.real.clamp(0, 1), ops.spectrum(v, cfg, 901), rtol=0, atol=2e-6
            )
            torch.testing.assert_close(v.mean((-1, -2)), z.real.mean((-1, -2)))

    def test_rotated_path_cannot_activate_an_invalid_target(self):
        mask = np.zeros((2, 2, 2, 48, 40), bool)
        mask[..., :32, :] = True
        original = mask.copy()
        original[0, 0, 0] = False
        target = mask.astype("f")
        target[0, 0, 1] = 0.0
        target[0, 0, 1, 0, 0] = 1.0
        mapped = dict(future_gpm_target=target, future_gpm_valid=mask)
        guidance.restrict_targets(
            mapped, dict(future_gpm_valid=original), (1.0, 5.0, 0.0, 0.0)
        )
        self.assertFalse(mask[0, 0].any())
        self.assertFalse((target[~mask] != 0).any())
        self.assertTrue(mask[1, 0, 0, 16, 20])
        self.assertFalse(mask[..., 32:, :].any())
        self.assertFalse((mask & ~original).any())

    def test_native_coordinates_and_head_border(self):
        for h, w in ((128, 160), (256, 320)):
            params = (0.978, 2.5, 0.65, -0.9)
            original = ops.native_matrix(params)
            affine = ops.resized(original, h, w)
            scale = np.array([w / 320, h / 240])
            points = np.array([[0, 0], [w - 1, h - 1], [w // 2, h // 3]])
            native = (points + 0.5) / scale - 0.5
            ref = (guidance.move(native, original) + 0.5) * scale - 0.5
            np.testing.assert_allclose(ref, guidance.move(points, affine), atol=1e-9)
            coords = ops.grid(params, h, w)[points[:, 1], points[:, 0]].numpy()
            np.testing.assert_allclose(
                (coords + 1) * [w / 2, h / 2] - 0.5, ref, atol=5e-5
            )
        cells = guidance.keep_cells((1.0, 5.0, 0.0, 0.0))
        self.assertEqual(cells.shape, (32, 40))
        self.assertTrue(cells[16, 20])
        self.assertFalse(cells[0, 0])


class WindowTests(unittest.TestCase):
    def test_event_protection_and_tail_lengths(self):
        # An event is indexed by the first state reached after the transition.
        # Frame 41 opens the left arm. Frame 120 closes the right arm.
        g = np.zeros((160, 2))
        g[41:, 0] = 1
        g[:120, 1] = 1
        tcp = np.zeros((160, 2, 3))
        tcp[45:, 0, 0] = 0.002
        k, event, protected, motion = windows.window_flags(g, tcp, False)
        np.testing.assert_array_equal(k, np.minimum(32, np.arange(159, 0, -1)))
        np.testing.assert_array_equal(np.flatnonzero(event), np.r_[9:41, 88:120])
        np.testing.assert_array_equal(np.flatnonzero(protected), np.r_[9:65, 88:136])
        np.testing.assert_array_equal(np.flatnonzero(motion), np.r_[13:45])
        self.assertTrue(windows.window_flags(g, tcp, True)[2].all())

    def test_capped_reallocation_and_repeat_order(self):
        counts = np.array([10, 40, 50])
        limits = np.array([1, 8, 40])
        result = windows.apportion(counts, limits, 15)
        self.assertEqual(result.sum(), 15)
        self.assertTrue((result <= limits).all())
        order = np.array([1, 1, 3, 3, 5, 5, 5])

        def take():
            return windows.balanced_occurrences(
                np.arange(len(order)), order, 6, np.random.default_rng(350)
            )

        np.testing.assert_array_equal(take(), take())
        self.assertEqual(set(order[take()[:3]]), {1, 3, 5})
        self.assertEqual(len(set(take())), 6)


class Window:
    def __init__(self, uid):
        self.uid = uid

    def slice(self, i, n):
        return self

    def to_pylist(self):
        return [dict(episode_uid=self.uid, t=0, quality="NoGuidance")]


class Rows:
    seed = 350
    preencoded = False
    folder = None

    def __init__(self, uid):
        self.table = Window(uid)
        self.transform = SimpleNamespace(apply=self.old_jitter)

    def old_jitter(self, _):
        raise AssertionError("Original jitter ran twice")

    def __len__(self):
        return 1

    def __getitem__(self, key):
        original = np.zeros((9, 384, 320, 3), dtype="u1")
        video = self.transform.apply(dict(video=original))["video"]
        return dict(
            clip=torch.from_numpy(np.stack(video)),
            prompt="move",
            action=torch.arange(80),
            draw=key,
        )


class CacheTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.uid = "sample0__episode0"
        self.n = 6
        self.path = self.base / (self.uid + ".npz")
        frames = []
        for t in range(self.n):
            for j in range(3):
                rgb = np.full((240, 320, 3), [40 + t * 20, j * 80, 6], dtype="u1")
                ok, b = cv2.imencode(".jpg", rgb)
                self.assertTrue(ok)
                frames.append(b)
        self.offsets = np.cumsum([0] + list(map(len, frames)), dtype=np.int64)
        self.data = np.concatenate(frames)
        np.savez(self.path, data=self.data, offsets=self.offsets)
        self.sha = light.digest(self.path)
        self.addCleanup(dataset.stream.cache_clear)

    def test_verify_cache_and_digest(self):
        target = self.base / "copy"
        target.mkdir()
        info = (self.n, self.sha)
        count, n = stage.verify_one(self.base, self.uid, info, target, decode=True)
        self.assertEqual(count, self.path.stat().st_size)
        self.assertEqual(n, self.n)
        self.assertEqual(light.digest(target / self.path.name), self.sha)
        (target / self.path.name).write_bytes(b"broken")
        with self.assertRaises(IOError):
            stage.verify_one(self.base, self.uid, info, target)
        self.path.write_bytes(b"x" * count)
        with self.assertRaises(IOError):
            dataset.stream(self.path, self.n, self.sha)
        buf = io.BytesIO()
        bad = self.offsets.copy()
        bad[2] = bad[1]
        np.savez(buf, data=self.data, offsets=bad)
        with self.assertRaises(ValueError):
            light.unpack(buf.getvalue(), n)

    def test_last_real_frame_and_joint_camera_switch(self):
        class Reader:
            def _decode_jpeg(self, b):
                return Image.fromarray(cv2.imdecode(np.frombuffer(b, np.uint8), 1))

        def layout(views, cameras, h, w):
            a, b, c = [np.asarray(views[key]) for key in cameras]
            return np.vstack(
                (
                    cv2.resize(a, (w, 256)),
                    np.hstack([cv2.resize(x, (w // 2, h - 256)) for x in (b, c)]),
                )
            )

        imports = {
            "openwam.dataloader.robotwin": SimpleNamespace(RoboTwinDataset=Reader),
            "openwam.dataloader.transforms.multiview": SimpleNamespace(
                assemble_multiview_layout=layout
            ),
        }
        orig = Rows(self.uid)
        saved = orig.transform
        config = recipe("relight")
        with (
            patch.dict(sys.modules, imports),
            patch.object(
                dataset, "load_index", return_value={self.uid: (self.n, self.sha)}
            ),
            patch.dict(os.environ, {"RT37_RELIGHT_CACHE": str(self.base)}),
        ):
            config["relight"]["manifest"] = self.path.name
            ds = dataset.VisualRows(orig, config, root=self.base)
            sample = ds[0, 8]
            clip = sample["clip"]
            np.testing.assert_allclose(
                clip[:, 10, 10, 0], [40, 120] + [140] * 7, atol=3
            )
            np.testing.assert_allclose(clip[0, 300, [10, 310], 1], [80, 160], atol=3)
            self.assertTrue(torch.equal(clip[-1], clip[2]))
            self.assertEqual(sample["draw"], (0, 8))
            self.assertEqual(sample["prompt"], "move")
            self.assertTrue(torch.equal(sample["action"], torch.arange(80)))
            self.assertIs(orig.transform, saved)
            ds.lights.clear()
            self.assertFalse(ds[0, 8]["clip"].any())
            with self.assertRaises(ValueError):
                dataset.relit_frames(self.path, self.n, self.sha, self.n - 1)

    def test_whole_episode_judgement(self):
        stats = np.zeros((self.n, 3, len(light.METRICS)))
        stats[:, :, -1] = 2
        self.assertEqual(light.judge(stats, self.n, True, True), [])
        for j, key in enumerate(light.METRICS[:-1]):
            y = stats.copy()
            y[-1, 2, j] = light.LIMITS[j] + 1e-8
            self.assertEqual(light.judge(y, self.n, True, True), [key])
        self.assertEqual(light.judge(stats, self.n, False, False), ["native", "paths"])
        with self.assertRaises(ValueError):
            light.judge(stats[:-1], self.n, True, True)
        self.assertEqual(light.judge(stats * 0, self.n, True, True), ["no_change"])
        rgb = light.lamps(self.uid)
        np.testing.assert_array_equal(rgb, light.lamps(self.uid))
        np.testing.assert_array_equal(rgb, rgb[:, 0:1].repeat(3, 1))

    def test_publish_mixed_manifest_and_reject_stale_source(self):
        samples = [
            dict(
                episode_uid=f"sample{j}__episode{i}",
                task_name=f"sample{j}",
                episode_length=self.n,
                sha256=f"{50 * j + i:064x}",
            )
            for j in range(50)
            for i in range(50)
        ]
        imports = {"rt37_cos10.stage": SimpleNamespace(samples=lambda: samples)}
        with patch.dict(sys.modules, imports):
            relight.prepare(self.base)
            row = relight.read_plan(self.base)["episodes"][self.uid]
            stats = np.zeros((self.n, 3, len(light.METRICS)))
            stats[:, :, -1] = 2.0
            rec = dict(
                **row,
                version=light.VERSION,
                joints="1" * 64,
                grey=light.lamps(self.uid)[:, 0].tolist(),
                consumed=True,
                success=True,
                top=stats.max((0, 1)).tolist(),
                mean=stats.mean((0, 1)).tolist(),
                source_bias_m=0.0,
                reasons=[],
                payload=self.sha,
                bytes=self.path.stat().st_size,
            )
            folder = self.base / "relit_v1"
            self.path.rename(folder / self.path.name)
            np.savez(self.base / "metrics" / self.path.name, values=stats)
            relight.write_json(self.base / "records" / (self.uid + ".json"), rec)
            relight.publish(self.base)
            manifest = self.base / "results/relight_index.json"
            self.assertEqual(
                dataset.load_index(manifest, folder), {self.uid: (self.n, self.sha)}
            )
            data = json.loads(manifest.read_text())
            for key, value in [
                ("sha256", "f" * 64),
                ("reasons", ["native"]),
                ("success", False),
                ("consumed", False),
                ("grey", [0.4] * 3),
                ("top", [10.0] * 9),
                ("bytes", 0),
            ]:
                broken = deepcopy(data)
                broken["episodes"][self.uid][key] = value
                relight.write_json(manifest, broken)
                with self.subTest(key=key), self.assertRaises(ValueError):
                    dataset.load_index(manifest, folder)
            stats[0, 1, 3] = 1
            np.savez(self.base / "metrics" / self.path.name, values=stats)
            with self.assertRaises(ValueError):
                relight.publish(self.base)


if __name__ == "__main__":
    unittest.main()
