"""Contract and regression tests for the second coarse scene. No queries to any held-out photo."""

import csv
from unittest import TestCase
from unittest.mock import patch as mock_patch
import numpy as np
import trimesh as tm
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
import clockwork as ref
import vehicles2 as cars
import forms
from contact import frame
from common import Grid
from levels import patch, join_cells
from chassis import grade_fit, at
from grade_field import blend
from repair_faces import safe_faces
from assemble_cars import identify
from crown_support import spur
from chronology import epoch_count


class Inputs(TestCase):
    def test_reject_nontraining_before_open(self):
        rows = list(
            csv.DictReader(
                ref.loc("split").read_text(encoding="utf-8-sig").splitlines()
            )
        )
        n = 0
        with mock_patch("clockwork.get", side_effect=AssertionError("file accessed")):
            for r in rows:
                if r["split"] != "train":
                    n += 1
                    with self.assertRaisesRegex(ValueError, "not train"):
                        ref.rgb(r["global_index"])
        self.assertEqual(n, ref.ev["split"]["val"] + ref.ev["split"]["test"])

    def test_projection_in_front_and_behind(self):
        cam = dict(
            w=400,
            h=300,
            K=[[320.0, 0.0, 200.0], [0.0, 320.0, 150.0], [0.0, 0.0, 1.0]],
            C=[4.0, 2.0, 1.0],
            R=np.eye(3),
            D=np.zeros(5),
        )
        p, z = ref.proj([[4, 2, 3], [5, 2, 3], [4, 2, 0], [4, 2, 1], [100, 2, 3]], cam)
        np.testing.assert_allclose(p[:2], [[200.0, 150.0], [360.0, 150.0]])
        self.assertTrue(np.isnan(p[2:]).all())
        np.testing.assert_equal(z, [2, 2, -1, 0, 2])

    def test_nonbyte_mask_preserves_orientation(self):
        a = np.arange(15).reshape(3, 5) % 3 == 0
        data = np.packbits(a).tobytes().hex()
        np.testing.assert_equal(cars.unpack(dict(h=3, w=5, data=data)), a)


class Vehicles(TestCase):
    def test_distinct_frames_and_adjacent_cars(self):
        one = dict(frame=3, boxfill=0.9, conf=0.8, xy=[2.0, 4.0])
        b = dict(one, conf=0.85, xy=[2.1, 4.0])
        c = dict(one, xy=[4.3, 4.0])
        d = dict(one, frame=5)
        self.assertEqual(cars.dedupe([one, d, c, b]), [b, c, d])

    def test_time_is_not_frame_count(self):
        with mock_patch("chronology.timestamp", side_effect=lambda i: float(i)):
            self.assertEqual(epoch_count([]), 0)
            self.assertEqual(epoch_count([82, 0, 82, 41, 1]), 2)
            self.assertEqual(epoch_count([5, 3, 8]), 1)

    def test_identity_is_one_to_one(self):
        refrow = dict(id="V0079", xy=[0, 1], yaw=0, size=[4, 1.8, 1.5])
        rows = [
            dict(refrow, xy=[0.06, 1]),
            dict(refrow, xy=[0.3, 1]),
            dict(refrow, xy=[5, 1]),
        ]
        ids, n = identify(rows, [refrow])
        self.assertEqual((n, ids[0], len(set(ids.values()))), (1, "V0079", 3))

    def test_shape_suggestion_requires_agreement(self):
        q = dict(kind="flatbed", size=[6, 2.5, 2.7])
        a = dict(sources=[21], best="machine", agree=1, margin=4.9)
        self.assertEqual(forms.suggestion(q, a, 0.91)[0], "flatbed")
        self.assertEqual(
            forms.suggestion(q, dict(a, sources=[3, 5, 6, 7], agree=2), 0.91)[0],
            "flatbed",
        )
        self.assertEqual(
            forms.suggestion(q, dict(a, sources=[3, 5, 7], agree=3), 0.91)[0], "tracked"
        )

    def test_excavator_is_bounded_and_supported(self):
        a = forms.tracked()
        np.testing.assert_allclose(np.ptp(a["v"], axis=0), [6, 2.50, 3.14])
        self.assertEqual(a["contacts"].shape, (4, 3))
        self.assertEqual(a["contacts"][:, 2].tolist(), [0] * 4)
        self.assertTrue(tm.Trimesh(a["v"], a["f"], process=False).is_volume)

    def test_plane_and_slope_cap(self):
        xy = np.array([[2.0, 1.0], [2.0, -1.0], [-2.0, 1.0], [-2.0, -1.0]])
        z = xy @ [0.04, -0.05] + 10
        np.testing.assert_allclose(grade_fit(xy, z, 10), [0.04, -0.05, 10], atol=1e-10)
        m = grade_fit(xy, xy @ [0.9, 0.8] + 13, 10)
        self.assertLessEqual(np.linalg.norm(m[:2]), 0.140001)
        self.assertLessEqual(abs(m[2] - 10), 0.450001)

    def test_missing_ground_cannot_pass(self):
        a = type("Catalog", (), dict(models={"tracked": forms.tracked()}))()
        floor = type(
            "Floor", (), dict(sample=lambda s, xy: np.array([0.0, 0.0, np.nan, np.nan]))
        )()
        row = dict(
            slope=[0.0, 0.0], z=0.0, kind="tracked", scale=[1.0, 1.0, 1.0], yaw=0.0
        )
        result = at(row, [0.0, 0.0], a, 0.0, floor)
        self.assertEqual(result[0], 2)
        self.assertEqual(np.isnan(result[5]).sum(), 2)

    def test_rotation_only(self):
        for yaw in [-90, 0, 89, 145, 255]:
            r = frame(yaw, [0.06, -0.045])
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(r), 1)

    def test_collinear_diagonal_keeps_area_and_count(self):
        v = np.array(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        )
        f = np.array([[0, 1, 2], [1, 0, 3]])
        g, edits = safe_faces(v, f)
        self.assertEqual(len(edits), 1)
        self.assertEqual(g.shape, f.shape)
        A = tm.Trimesh(v, g, process=False)
        self.assertAlmostEqual(A.area, 1.0)
        self.assertTrue((A.area_faces > 0).all())
        self.assertTrue((A.face_normals[:, 2] < 0).all())
        np.testing.assert_equal(f, [[0, 1, 2], [1, 0, 3]])

    def test_orphan_collinear_rejected(self):
        with self.assertRaises(AssertionError):
            safe_faces([[0, 0, 0], [0.3, 0, 0], [1, 0, 0]], [[0, 1, 2]])


class Geography(TestCase):
    def test_join_requires_adjacent_and_similar_height(self):
        mask = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0]], bool)
        z = np.array([[3.0, 3.2, 0.0, 0.0], [0.0, 0.0, 3.0, 4.0], [3.0, 0.0, 0.0, 0.0]])
        ids = join_cells(mask, z, 0.39)
        self.assertEqual(ids[0, 0], ids[0, 1])
        self.assertEqual(len(np.unique(ids[mask])), 4)
        self.assertTrue((ids[~mask] == 0).all())
        self.assertFalse(join_cells(~np.ones_like(mask), z, 0.39).any())

    def test_sheet_has_real_opening(self):
        g = Grid(dict(x0=0.0, y0=0.0, step=1, nx=3, ny=3))
        mask = np.ones((3, 3), bool)
        mask[1, 1] = False
        r, c = np.nonzero(mask)
        v, f = patch(g, r, c, np.full(len(r), 3.0))
        shape = unary_union([Polygon(x[:, :2]) for x in v[f]])
        self.assertAlmostEqual(shape.area, 8.0)
        self.assertFalse(shape.covers(Point(1.5, 1.5)))
        self.assertEqual(len(shape.interiors), 1)

    def test_road_blend_excludes_blank_cells(self):
        prior = np.zeros((12, 12))
        mask = np.ones(prior.shape, bool)
        mask[:, 5] = False
        active = np.zeros_like(mask)
        active[5, 4] = True
        target = prior.copy()
        target[active] = 1.0
        z = blend(prior, target, active, mask, active, ~active)
        self.assertGreater(z[5, 4], 0.9)
        np.testing.assert_equal(z[:, 5:], prior[:, 5:])
        self.assertFalse(prior.any())

    def test_branches_not_degenerate_on_axis(self):
        for v in [*np.eye(3), [-1.0, -0.32, -0.5]]:
            xyz, tri, tag = spur(np.zeros(3), np.asarray(v))
            mesh = tm.Trimesh(xyz, tri, process=False)
            self.assertTrue(np.isfinite(xyz).all() and mesh.is_volume)
            self.assertEqual(len(xyz), len(tag))
            self.assertTrue((tag > 0).all())
