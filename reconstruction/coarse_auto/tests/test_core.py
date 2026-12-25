"""Synthetic regression cases. The only disk input is a miniature model-only manifest."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh as tm
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "auto")]
temp = tempfile.TemporaryDirectory(prefix="coarse-test-")
root = Path(temp.name)
(root / "tmp").mkdir()
wd = Path.cwd()
os.chdir(root)
os.environ["UPSTREAM"] = str(root)
(root / "job.json").write_text(json.dumps(dict(id="neutral", files={})))
import freeze
import run

subprocess.run(run.command("compile"), check=True)
from breaks import evaluate
from contact import min_gap, set_slope, slope0
from fences import fences, occludes
from gable import fit, plane_z
from geomcheck import verify
from joints import checks, roof_heights, upward_faces, volume
from payload import visible
from prepare import ordergap
from scene import depth, file
from seat import projection
from street import canopy_candidate
from support import local, plane_group
from surface import area, curb_overlay, split_line


def tearDownModule():
    os.chdir(wd)
    temp.cleanup()


class InputPolicy(unittest.TestCase):
    def test_small_depth_payload_and_truncation(self):
        path = root / "small.bin"
        z = np.arange(12, dtype="<f4").reshape(3, 4)
        payload = b"4&3&1&" + z.tobytes()
        path.write_bytes(payload)
        np.testing.assert_array_equal(depth(path), z)
        for invalid in [payload[:-1], payload + b"!", b"invalid"]:
            path.write_bytes(invalid)
            with self.assertRaises(ValueError):
                depth(path)

    @classmethod
    def setUpClass(cls):
        p = root / "up"
        p.mkdir()
        cls.p = p
        for k in [
            "land.npz",
            "grid.npz",
            "plane.npz",
            "V5.blend",
            "material_views.npz",
            "built.npy",
            "evidence.npz",
            "water.npz",
            "car_masks.json",
            "proposal_index.json",
            "cloud.npz",
            "frame.JPG.geometric.bin",
            "frame.npz",
        ]:
            (p / k).write_bytes(b"x")
        for name, value in [
            ("config", {"block_rect_xy_m_local": [1, 2, 3, 4], "freeze_path": "split.json"}),
            (
                "split",
                {
                    "photos": [
                        {"group": "modeling", "rel_path": "frame.JPG"},
                        {"group": "backup", "rel_path": "other.JPG"},
                    ]
                },
            ),
            ("geom", {"frames": [{"name": "frame.JPG"}]}),
            ("domain", {"views": ["frame.JPG"]}),
            ("inventory", []),
        ]:
            (p / (name + ".json")).write_text(json.dumps(value))
        cls.recipe = {
            "templates": "library",
            "scenes": [
                dict(
                    id="new",
                    config="config.json",
                    assembly=".",
                    geometry="geom.json",
                    depth=".",
                    masks=".",
                    cloud="cloud.npz",
                )
            ],
        }
        cls.spec = freeze.build(p, cls.recipe)

    def test_no_photo_resolution(self):
        run.verify_lock(self.p, self.spec)
        self.assertFalse((self.p / "frame.JPG").exists())
        self.assertEqual(self.spec["scenes"][0]["offset"], [1, 3, 0])

    def test_unregistered_frame(self):
        t = copy.deepcopy(self.spec)
        t["scenes"][0]["frames"][0]["name"] = "other.JPG"
        with self.assertRaises(ValueError):
            run.verify_lock(self.p, t)

    def test_backup(self):
        for role in ["backup", "holdout", "reference", ""]:
            t = copy.deepcopy(self.spec)
            t["scenes"][0]["frames"][0]["role"] = role
            with self.assertRaises(ValueError):
                run.guard_lock(t)

    def test_unsafe_input(self):
        for name in ["/tmp/a.bin", "../old.npz", "hidden.jpg"]:
            t = copy.deepcopy(self.spec)
            t["files"][name] = "a" * 64
            with self.assertRaises(ValueError):
                run.guard_lock(t)

    def test_bad_hash(self):
        t = copy.deepcopy(self.spec)
        t["files"]["cloud.npz"] = "1" * 64
        with self.assertRaises(ValueError):
            run.verify_lock(self.p, t)

    def test_moved_dimensions(self):
        t = copy.deepcopy(self.spec)
        t["scenes"][0]["cell_m"] = 0.20
        with self.assertRaises(ValueError):
            run.guard_lock(t)

    def test_nonempty_rejected(self):
        old = root / "existing"
        old.mkdir()
        file0 = old / "keep"
        file0.write_text("safe")
        with self.assertRaises(ValueError):
            run.destination(old, self.p)
        self.assertEqual(file0.read_text(), "safe")

    def test_official_output_rejected(self):
        out = self.p / "runs" / "candidate"
        with self.assertRaises(ValueError):
            run.destination(out, self.p)
        self.assertFalse(out.exists())

    def test_unlisted_file(self):
        with self.assertRaises(ValueError):
            file("up/grid.npz")


class Ground(unittest.TestCase):
    def test_caution(self):
        self.assertEqual(
            ordergap(
                np.repeat(np.arange(2), 6),
                np.r_[0, 0, 0, 0.45, 0.46, 0.49, 0, 0, 0, 0.01, 0.01, 0.4],
                3,
            ).tolist(),
            [True, False, False],
        )

    def test_crease_and_ramp(self):
        I, J = np.mgrid[-2.55:2.56:0.11, -0.61:0.611:0.062]
        A = np.c_[I.ravel(), J.ravel(), (0.015 * I + 0.17 * (J > 0)).ravel()]
        fit0 = evaluate(A, np.zeros(2), 0.0)
        self.assertIsNotNone(fit0)
        self.assertAlmostEqual(abs(fit0["evidence"]["jump_m"][1]), 0.17, places=3)
        A[:, 2] = 0.015 * A[:, 0] + 0.3 * A[:, 1]
        self.assertIsNone(evaluate(A, np.zeros(2), 0.0))

    def test_wet_and_building_occlusion(self):
        z = np.zeros((9, 9))
        a = z.astype(bool)
        w = a.copy()
        w[:, 4] = True
        E = fences(z, w, a, 0.15)
        q = occludes(
            E, np.array([[4, 2]]), np.array([[[4, 3], [4, 5], [4, 6]]]), np.ones((1, 3), bool)
        )
        self.assertEqual(q.tolist(), [[False, True, True]])

    def test_masked_observation_poison(self):
        y, x = np.mgrid[:18, :18]
        z = 0.011 * y - 0.014 * x
        h = (x >= 7) & (x <= 10) & (y >= 7) & (y <= 10)
        a = np.zeros_like(h)
        Q = dict(z=z, obs=~a, raw=z, direct=~a, weak=a, occ=a, wet=a, bld=a, bad=a)
        u = local(Q, np.s_[:, :], h)
        v = local(Q, np.s_[:, :], h, poison=True)
        for m, n in zip(u, v):
            np.testing.assert_equal(m, n)
        est = plane_group(*u, h)
        self.assertTrue(est["usable"])
        self.assertLess(abs(est["pred"] - z[h]).max(), 0.0001)
        self.assertTrue(est["accepted"].all())

    def test_no_inference_without_evidence(self):
        z = np.full((8, 8), np.nan)
        f = np.zeros(z.shape, bool)
        h = f.copy()
        h[3, 3] = True
        self.assertIsNone(plane_group(z, f, f, h))

    def test_cut_preserves_area(self):
        t = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
        tagged = split_line(t, np.zeros(2), np.array([1.0, 0]), 0.45)
        self.assertEqual({r[0] for r in tagged}, {1, -1})
        vals = area(np.array([r[1] for r in tagged]))
        self.assertGreater(vals.min(), 0)
        self.assertAlmostEqual(sum(vals), 0.5)

    def test_disjoint_kerb(self):
        t = np.array([[[0.0, 0, 0], [1, 0, 0], [1, 1, 0]], [[0.0, 0, 0], [1, 1, 0], [0, 1, 0]]])
        r = dict(
            origin=[0, 0],
            u=[0, 1],
            n=[1, 0],
            lo=-2.0,
            hi=3.0,
            evidence=dict(cut=0.36, fits=[[0, 0], [0, 0.16]]),
        )
        v, c, s, ok, d, w = curb_overlay(
            t, np.array([1, 2]), np.ones(2, "i"), np.ones(2, bool), np.zeros(2, "i"), r
        )
        self.assertTrue(len(w) > 0)
        self.assertTrue(np.all(s[d != 0] == 2))
        self.assertFalse(ok[d != 0].any())
        self.assertAlmostEqual(sum(area(v)), 1.0)
        self.assertAlmostEqual(np.ptp(np.array(w)[:, :, 2]), 0.16)


class Assembly(unittest.TestCase):
    def test_grade_is_rigid(self):
        beta = np.array([0.04, -0.063])
        M = np.diag([1.1, 0.93, 1.04, 1.0])
        Q = set_slope(M, beta)
        np.testing.assert_allclose(Q[:3, :3].T @ Q[:3, :3], M[:3, :3].T @ M[:3, :3], atol=1e-10)
        np.testing.assert_allclose(slope0(Q), beta)

    def test_tilt_projection(self):
        x = np.array([[1.0, 1], [1, -1], [-1, 1], [-1, -1]])
        g = x @ np.array([0.035, 0.045])
        u = projection(x, g, 0.04)
        self.assertLessEqual(np.ptp(g + x @ u), 0.0400001)
        self.assertIsNone(projection(x, np.array([0, 0.2, 0.2, 0]), 0.025))

    def test_triangle_gap(self):
        t = np.array([[[0.0, 0, 0], [1.0, 0, 0], [0.0, 1.0, 0]]])
        v = t + [0, 0, 0.05]
        self.assertAlmostEqual(min_gap(v, t)[0, 0], 0.05)
        self.assertAlmostEqual(min_gap(t, v)[0, 0], -0.05)
        self.assertGreater(min_gap(v + [3, 0, 0], t)[0, 0], 1.0e6)

    def test_roof_from_points(self):
        y, x = np.mgrid[0.1:6:0.25, 0.1:10:0.25]
        X = np.c_[x.ravel(), y.ravel()]
        z = 5.0 - 0.3 * abs(X[:, 1] - 3.0)
        p = box(0, 0, 10, 6)
        q, model = fit(p, X, z)
        self.assertIsNotNone(model)
        self.assertLess(np.median(abs(plane_z(X, model) - z)), 0.002)
        v, f = volume(p, lambda a: 0.0, lambda a: float(plane_z(a, model)), model)
        checks(v, f)
        self.assertTrue(np.allclose(roof_heights(upward_faces(v[f]), X), z, atol=0.003))

    def test_no_unsupported_canopy(self):
        q = dict(top=4, bottom=0, clipped=False)
        s = dict(perimeter=20, behind_m=0, support_m=0.1)
        m = dict(chosen="gable", screen=["wall conflict"])
        self.assertFalse(canopy_candidate("x", q, s, m))
        s.update(behind_m=3.0)
        self.assertTrue(canopy_candidate("x", q, s, m))
        q.update(clipped=True)
        self.assertFalse(canopy_candidate("x", q, s, m))


class Radio(unittest.TestCase):
    def setUp(self):
        m = tm.creation.box()
        self.v = np.asarray(m.vertices, "<f4")
        self.f = np.asarray(m.faces, "<i4")

    def test_clean_layer(self):
        self.assertFalse(2 in visible("display", "ground", "placeholder"))
        self.assertFalse(2 in visible("join", "wall", "inferred"))
        self.assertFalse(2 in visible("candidate", "candidate", "unknown"))
        self.assertTrue(2 in visible("core", "wall", "inferred"))
        self.assertNotIn(3, visible("common", "roof", "inferred"))
        with self.assertRaises(AssertionError):
            visible("common", "water", "placeholder")

    def test_legal_sheet(self):
        self.assertEqual(verify(self.v, self.f[:1])["open_edges"], 3)

    def test_connected_volumes(self):
        v = np.vstack([self.v + [3 * i, 0, 0] for i in range(5)]).astype("f")
        f = np.vstack([self.f + i * 8 for i in range(5)])
        tags = np.repeat(np.arange(5), len(self.f))
        self.assertTrue(verify(v, f, True, tags)["closed"])
        with self.assertRaises(ValueError):
            verify(v, f[:-1], True, tags[:-1])
        with self.assertRaises(ValueError):
            verify(v, f, True, np.where(tags == 4, 3, tags))

    def test_bad_index(self):
        for index in [-1, 999]:
            f = self.f.copy()
            f[1, 0] = index
            with self.assertRaises(ValueError):
                verify(self.v, f)

    def test_bad_scalar(self):
        for value in (np.nan, np.inf):
            v = self.v.copy()
            v[0, 0] = value
            with self.assertRaises(ValueError):
                verify(v, self.f)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            verify(self.v, np.vstack([self.f, self.f[:1, ::-1]]))

    def test_orientation(self):
        f = self.f.copy()
        f[0] = f[0, ::-1]
        with self.assertRaises(ValueError):
            verify(self.v, f)

    def test_degenerate(self):
        f = self.f.copy()
        f[1, 1] = f[1, 0]
        with self.assertRaises(ValueError):
            verify(self.v, f)

    def test_nonmanifold(self):
        v = np.vstack([self.v, [[0.0, 0.0, 5.0]]])
        f = np.vstack([self.f, [*self.f[0, :2], 8]])
        with self.assertRaises(ValueError):
            verify(v, f)


if __name__ == "__main__":
    unittest.main(verbosity=2)
