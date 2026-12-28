"""No assets or Blender required. Use actual reopened and compiled geometry."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from coreio import load, sha
from scene_pipeline.bridge import build_exchange
from scene_pipeline.lod22.snapshot import resolve
from scene_pipeline.welded.compiler import compile_scene
from test_exchange_bridge import _box, fixture


def tire():
    vertices, faces = _box(0.06, 0.07, 0.14)
    return vertices.astype(float)[faces]


def plane():
    return np.array([[[-1, -1, 0], [1, -1, 0], [1, 1, 0]],
                     [[-1, -1, 0], [1, 1, 0], [-1, 1, 0]]], float)


class TireClearance(unittest.TestCase):
    def test_exact_sloped_contact_survives_clipping(self):
        from scene_pipeline.clearance import clearance

        ground = plane()
        face = np.array([[[.5, .875, 0.], [-.109375, -.4375, 0.], [.21875, .765625, 0.]]])
        for arr in (ground, face):
            arr[..., 2] = arr[..., 0] / 8 + arr[..., 1] / 16
        self.assertEqual(clearance(face, ground)["min_clearance_m"], 0.)

    def test_center_touches_but_all_four_treads_penetrate(self):
        from scene_pipeline.clearance import measure

        wheels, land = {}, []
        for i, x in enumerate((-3, -1, 1, 3), 1):
            wheels[str(i)] = tire() + [x, 0, 0]
            ground = plane()
            ground[..., 2] = ground[..., 0] / 4
            land.extend(ground + [x, 0, 0])
        report = measure({"car": wheels}, [np.array(land)])
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(report["expected"], 4)
        self.assertEqual(report["negative"], 4)
        self.assertEqual(report["fully_covered"], 4)
        for row in report["vehicles"]["car"].values():
            self.assertAlmostEqual(row["min_clearance_m"], -0.015)

    def test_interior_peak_missed_by_all_wheel_vertices(self):
        from scene_pipeline.clearance import clearance

        rim = plane()[[0, 0, 0, 1], [0, 1, 2, 2]]
        peak = np.array([0.025, 0.03, 0.04])
        ground = np.stack([rim, np.roll(rim, -1, axis=0), np.tile(peak, (4, 1))], axis=1)
        data = clearance(tire(), ground[:, ::-1])
        self.assertAlmostEqual(data["min_clearance_m"], -0.04)
        self.assertEqual(data["coverage"], "full")

    def test_edge_crossing_minimum_and_vertical_side(self):
        from scene_pipeline.clearance import clearance

        # Two crossing ridges. Neither mesh has a vertex at the minimum.
        ridge = np.array([[[-1., 0., .1], [1., 0., .1], [0., 1., -.9]],
                          [[-1., 0., .1], [1., 0., .1], [0., -1., -.9]]])
        side = np.array([[[0., -.1, 0.], [0., .1, 0.], [0., .1, .3]]])
        self.assertAlmostEqual(clearance(side, ridge)["min_clearance_m"], -.1)
        self.assertAlmostEqual(clearance(tire(), ridge)["min_clearance_m"], -.1)

    def test_holes_and_unknown_wheels_are_not_success(self):
        from scene_pipeline.clearance import measure

        objects = {"one": {"a": tire(), "b": tire() + [10, 0, 0]}, "legacy": {}}
        data = measure(objects, [plane()[:1]])
        self.assertEqual(data["expected"], 8)
        self.assertEqual(data["identified"], 2)
        self.assertEqual(data["fully_covered"], 0)
        self.assertEqual(data["status"], "UNVERIFIED")
        rows = data["vehicles"]["one"]
        self.assertEqual(rows["a"]["coverage"], "partial")
        self.assertEqual(rows["b"]["coverage"], "none")
        self.assertIsNone(rows["b"]["min_clearance_m"])
        self.assertEqual(measure({}, [])["status"], "N/A")

    def test_both_readbacks_use_same_visible_wheels(self):
        from scene_pipeline.clearance import from_render

        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            root = fixture(d / "batch")
            assembly = root / "assembly"
            source = from_render(assembly / "render.npz", load(assembly / "inventory.json"))
            inputs = build_exchange(root, d / "exchange", "synthetic", "test")
            compile_scene(resolve(inputs), d / "out")
            report = load(d / "out/tire_clearance.json")
            self.assertEqual(report["manifest_sha256"], sha(d / "out/rt/manifest.json"))
            self.assertEqual(report["result"]["expected"], 8)
            self.assertEqual(report["result"]["fully_covered"], 8)
            self.assertEqual(report["result"]["status"], "CLEAR")
            self.assertEqual(report["result"], source)

    def test_unlabeled_parts_keep_denominator(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            root = fixture(d / "batch", legacy=True)
            inputs = build_exchange(root, d / "exchange", "synthetic", "test")
            compile_scene(resolve(inputs), d / "out")
            data = load(d / "out/tire_clearance.json")["result"]
            self.assertEqual(data["status"], "UNVERIFIED")
            self.assertEqual(data["expected"], 8)
            self.assertEqual(data["identified"], 0)

    def test_readback_skips_water_and_candidates_but_preserves_review(self):
        from scene_pipeline.clearance import from_render

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "render.npz"
            inv = [dict(id="car", status="review", cls="vehicle"),
                   dict(id="unused", status="candidate", cls="vehicle")]
            parts = np.repeat(np.arange(5), len(tire()))
            faces = np.tile(tire(), (5, 1, 1))
            data = dict(id=["car", "water"], index=np.r_[np.zeros(len(faces), int), 1, 1],
                        layer=np.r_[np.full(len(faces), 9), 6, 6],
                        xyz=np.concatenate((faces, plane() + [0, 0, 1])))
            np.savez(path, **data, car_parts=parts)
            report = from_render(path, inv)
            self.assertEqual(report["expected"], 4)
            self.assertEqual(report["identified"], 4)
            self.assertEqual(report["status"], "UNVERIFIED")
            self.assertEqual(report["negative"], 0)
            self.assertEqual(report["fully_covered"], 0)
            parts[parts == 4] = 8
            np.savez(path, **data, car_parts=parts)
            with self.assertRaisesRegex(ValueError, "wheel labels"):
                from_render(path, inv)


if __name__ == "__main__":
    unittest.main()
