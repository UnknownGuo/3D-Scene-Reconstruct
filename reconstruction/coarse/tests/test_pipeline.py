"""Geometry invariants, malformed input, and independent end-to-end fixture tests."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fixture import mock

from canopies import split
from cars import consensus
from common import Grid, Scene, decode, groupfile, read, save
from geo import draw
from place import frame
from prepare import align_mask, input_ok
from structure import seams
from terrain import mesh

ROOT = Path(__file__).resolve().parents[1]


class Basics(unittest.TestCase):
    def test_changed_origin_and_spacing(self):
        g = Grid(dict(nx=97, ny=83, step=0.37, x0=212.81, y0=-339.63))
        r, c = np.indices(g.shape)
        np.testing.assert_array_equal(g.rc(g.xy(r, c)), np.stack([r, c], axis=-1))
        self.assertFalse(bool(g.value(np.ones(g.shape, bool), [211, -340], False)))

    def test_coverage_resample(self):
        a = np.array([[1, 0, 0], [0, 1, 1]], bool)
        g = Grid(dict(nx=12, ny=8, x0=-1, y0=-2, step=0.25))
        b = align_mask(a, dict(nx=3, ny=2, x0=-1, y0=-2, step=1), g)
        np.testing.assert_array_equal(b, np.kron(a, np.ones((4, 4), bool)))

    def test_projection_ignores_hole_and_stitches(self):
        rng = np.random.default_rng(28)
        for h, w, s in [(57, 61, 0.5), (113, 91, 0.33), (83, 129, 0.72)]:
            g = Grid(dict(nx=w, ny=h, x0=19.4, y0=-42.3, step=s))
            r, c = np.indices(g.shape)
            cat = np.where(c < w * 0.6, 2, 4).astype("u1")
            cat[(r > 4) & (r < 21) & (c > 8) & (c < 24)] = 255
            cat[(r > 33) & (c < 29)] = 255
            cat[rng.random(g.shape) < 0.02] = 255
            grade = 0.04 * np.sin(r * 0.16) + 0.02 * np.cos(c * 0.55)
            parts = list(mesh(g, dict(cat=cat, grade=grade), 12))
            self.assertGreater(seams(g, cat != 255, parts)["triangles"], 0)
            copied = np.full(g.shape, 255, "u1")
            for meta, v, f, _ in parts:
                q = np.c_[(v[:, :2] - g.origin) / g.s, 100 - v[:, 2]]
                ids, _ = draw(w, h, q, f)
                self.assertFalse(np.any((ids >= 0) & (copied != 255)))
                copied[ids >= 0] = meta["cat"]
            np.testing.assert_array_equal(copied, cat)

    def test_reject_open_seam(self):
        g = Grid(dict(nx=13, ny=9, x0=7, y0=-11, step=0.5))
        items = list(mesh(g, dict(cat=np.full(g.shape, 2, "u1"), grade=np.zeros(g.shape)), 8))
        m, v, f, p = items[0]
        items[0] = (m, v, f[:-1], p)
        with self.assertRaises(ValueError):
            seams(g, np.ones(g.shape, bool), items)

    def test_vehicle_consensus(self):
        def record(x, angle, i):
            return dict(xy=[x, 1.0], axis=angle, frame=i, length=4.4, width=1.8, boxfill=0.8)

        rows = [
            record(-0.05, 179, 11),
            record(0.05, 1, 12),
            record(0.02, 2, 12),
            record(3.4, 90, 11),
            record(3.5, 89, 21),
        ]
        groups = consensus(rows)
        self.assertEqual(len(groups), 2)
        self.assertEqual([a["n"] for a in groups], [2, 2])
        self.assertLess(abs(groups[0]["yaw"]), np.deg2rad(3))
        self.assertEqual(consensus([]), [])

    def test_tilt_vehicle(self):
        for angle in [0, 87, -131, 359]:
            A = frame(angle, [0.08, -0.04])
            self.assertAlmostEqual(np.linalg.det(A), 1.0)
            np.testing.assert_allclose(A.T @ A, np.eye(3), atol=1.0e-10)
            v = np.array([[2, 1, 0], [-2, -1, 0]]) @ A.T
            np.testing.assert_allclose(v[:, 2], v[:, :2] @ [0.08, -0.04])

    def test_zero_canopy(self):
        g = Grid(dict(nx=11, ny=9, x0=-4, y0=25, step=0.5))
        z = np.zeros(g.shape)
        self.assertFalse(split(g, z, z > 0).any())


class Integrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "work")
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        x = patch.dict(
            os.environ, {"SCENE_WORK": str(self.home / "w"), "SCENE_OUT": str(self.home / "out")}
        )
        x.start()
        self.addCleanup(x.stop)
        self.cfg = mock(self.home / "input")
        self.s = Scene(self.cfg)

    def test_input_valid(self):
        g, ev, e, core = input_ok(self.s)
        self.assertEqual(ev["split"], dict(train=5, val=1, test=1))
        self.assertEqual(g.shape, e.shape)
        self.assertTrue(np.all(~core | e))

    def test_reject_bad_class(self):
        data = read(self.cfg)
        data["class_names"][1:3] = data["class_names"][1:3][::-1]
        save(self.cfg, data)
        with self.assertRaisesRegex(ValueError, "schema"):
            Scene(self.cfg)

    def test_reject_changed_coverage(self):
        q = self.s.path("coverage") / "coverage_masks.npz"
        q.write_bytes(q.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "mask mismatch"):
            input_ok(self.s)

    def test_reject_leaked_test(self):
        a = self.s.path("split")
        a.write_text(a.read_text().replace("1,1,train", "1,1,test"))
        with self.assertRaisesRegex(ValueError, "split mismatch"):
            input_ok(self.s)

    def test_reject_incompatible_reference_frame(self):
        f = self.s.source / "product/manifest.json"
        m = read(f)
        m["source_to_local"][0][0] = 2.0
        save(f, m)
        with self.assertRaisesRegex(ValueError, "rigid frame"):
            input_ok(self.s)

    def test_reject_damaged_labels(self):
        f = self.s.source / "product/faces.npz"
        f.write_bytes(f.read_bytes() + b"altered")
        with self.assertRaisesRegex(ValueError, "face labels mismatch"):
            input_ok(self.s)

    def test_zero_objects_and_bad_faces(self):
        groupfile(self.s, "empty", [])
        self.assertEqual(list(decode(self.s, "empty")), [])
        with self.assertRaisesRegex(ValueError, "invalid vertices"):
            groupfile(self.s, "bad", [({}, np.eye(3), np.array([[0, 1, 3]]), None)])


class E2E(unittest.TestCase):
    def check_case(self, rich):
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as t:
            p = Path(t)
            cfg = mock(p / "bundle", rich)
            run = [sys.executable, "run.py", "--config", str(cfg), "--dest", str(p / "result")]
            subprocess.run(run, cwd=ROOT, check=True, timeout=120)
            name = read(cfg)["id"]
            summary = p / "result" / "work" / name
            out = read(summary / "summary.json")
            test = read(summary / "reopen.json")
            self.assertEqual(out["objects"], test["objects"])
            self.assertEqual(out["triangles"], test["triangles"])
            self.assertTrue(test["isolated"])
            self.assertLess(test["max_delta"], 0.00024)
            self.assertEqual(test["templates"], int(rich))
            groups = test["groups"]
            self.assertEqual(
                [groups[k] for k in ("buildings", "vehicles", "trees")], [4, 1, 2] if rich else [0, 0, 0]
            )
            self.assertEqual(test["stems"], 2 if rich else 0)
            check = out["floor_test"]
            self.assertEqual(sum(check[k] for k in ("outside", "missed", "extra", "bad_labels")), 0)
            self.assertGreater(out["regions"]["combined"]["missing"], 0.0)
            self.assertFalse(out["overlaps"])
            self.assertEqual(
                out["regions"]["combined"]["domain"],
                out["regions"]["outside"]["domain"] + out["regions"]["core"]["domain"],
            )
            if rich:
                vehicles = read(summary / "vehicles.json")
                self.assertEqual(vehicles[0]["count"], 5)
                self.assertLess(np.linalg.norm(np.asarray(vehicles[0]["xy"]) - [0, 32]), 0.3)
                self.assertEqual(
                    sorted(int(round(x["high"])) for x in read(summary / "buildings.json")),
                    [8, 15, 19, 35],
                )
                self.assertTrue(
                    any(len(x["poly"]["coordinates"][0]) > 5 for x in read(summary / "footprints.json"))
                )
            else:
                self.assertIsNone(out["regions"]["core"]["retained_rate"])
            subprocess.run(run + ["--verify-only"], cwd=ROOT, check=True, timeout=30)
            self.assertEqual(read(p / "result/verify_run.json")["sha256"], test["sha"])
            self.assertNotEqual(
                subprocess.run(run, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode,
                0,
            )

    def test_variable_counts_and_crossing(self):
        self.check_case(True)

    def test_no_objects_no_core(self):
        self.check_case(False)


if __name__ == "__main__":
    unittest.main()
