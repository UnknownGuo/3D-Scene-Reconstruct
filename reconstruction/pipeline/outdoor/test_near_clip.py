"""Compare the C evidence and production depth buffers with analytic ray/triangle hits."""
import unittest
from unittest.mock import patch
import numpy as np
import t12_evidence as evidence
import view


def camera(size=4):
    return np.eye(3), np.zeros(3), np.zeros(3), np.eye(3), size, size


def intersection(t, x, y):
    # Origin + d * [x, y, 1] = A + beta * (B-A) + gamma * (C-A).
    ray = np.array([x, y, 1.0])
    m = np.column_stack([ray, t[0] - t[1], t[0] - t[2]])
    d, beta, gamma = np.linalg.solve(m, t[0])
    return d, beta, gamma


class CameraClip(unittest.TestCase):
    def setUp(self):
        self.tri = np.array([[0, 0, 1], [8, 0, 1], [0, 12, -1]], float)
        self.color = np.array([[75, 110, 204]], "u1")

    def test_crossing_in_both_buffers_has_original_barycentrics(self):
        t = self.tri
        d, u, v = intersection(t, 1.5, 1.5)
        self.assertAlmostEqual(d, .8)
        for t in (self.tri, self.tri[::-1], np.roll(self.tri, 1, axis=0)):
            d, u, v = intersection(t, 1.5, 1.5)
            with self.subTest(renderer="evidence"):
                image, z = evidence.render(t[None], self.color, camera())
                self.assertAlmostEqual(float(z[1, 1]), d, places=6)
                np.testing.assert_array_equal(image[1, 1], self.color[0])
            with self.subTest(renderer="production"):
                z, ids, bc = view.raster(view.camera_xyz(t[None], camera()), 4, 4)
                self.assertEqual(ids[1, 1], 0)
                self.assertAlmostEqual(float(z[1, 1]), d, places=6)
                np.testing.assert_allclose(bc[1, 1], [u, v], atol=1e-6)

    def test_signed_preprojected_api(self):
        p = np.ascontiguousarray(self.tri.copy())
        p[:, :2] /= p[:, 2:]
        z = np.full((4, 4), np.inf, "f")
        buf = np.zeros((4, 4, 3), "u1")
        evidence.lib.raster(1, 4, 4, p.ctypes.data, self.color.ctypes.data, z.ctypes.data, buf.ctypes.data)
        self.assertAlmostEqual(float(z[1, 1]), .8, places=6)

    def test_on_plane_and_two_behind_do_not_mirror(self):
        for z in ((1, 1, 0), (2, -1, -3), (-1, -3, -5), (1, 1, 1)):
            t = self.tri.copy()
            t[:, 2] = z
            _, dep = evidence.render(t[None], self.color, camera())
            proj = view.camera_xyz(t[None], camera())
            surface, ids, bary = view.raster(proj, 4, 4)
            for y, x in np.ndindex((4, 4)):
                d, beta, gamma = intersection(t, x+.5, y+.5)
                seen = d > 0 and min(beta, gamma, 1-beta-gamma) >= 0
                with self.subTest(depths=z, x=x, y=y):
                    self.assertEqual(dep[y, x] < 1e7, seen)
                    self.assertEqual(ids[y, x] >= 0, seen and d >= .01)
                    if seen:
                        self.assertAlmostEqual(float(dep[y, x]), d, places=6)
                        self.assertAlmostEqual(float(surface[y, x]), d, places=6)
                        np.testing.assert_allclose(bary[y, x], [beta, gamma], atol=1e-6)

    def test_reject_invalid_evidence_buffers_before_native_call(self):
        tri = self.tri[None]
        cases = [(tri, np.zeros((1, 4), "u1"), camera()),
                 (tri, np.tile(self.color, (2, 1)), camera()),
                 (tri, self.color.ravel(), camera()),
                 (tri[:, :2], self.color, camera()),
                 (self.tri, self.color, camera()),
                 (tri, self.color, camera(0))]
        with patch.object(evidence.lib, "raster_camera") as draw:
            for geometry, colors, pose in cases:
                with self.subTest(shape=geometry.shape, rgb=colors.shape, size=pose[-1]):
                    with self.assertRaisesRegex(ValueError, "invalid evidence array"):
                        evidence.render(geometry, colors, pose)
            draw.assert_not_called()

    def test_invalid_and_degenerate_before_cast(self):
        t = self.tri.copy()
        t[1, 2] = np.nan
        with self.assertRaises(ValueError):
            evidence.render(t[None], self.color, camera())
        _, d = evidence.render(np.zeros((1, 3, 3)), self.color, camera())
        self.assertTrue((d > 1e7).all())

    def test_prefilter_only_culls_when_a_common_plane_excludes_all_vertices(self):
        from inspect_holdout import filter_tri
        tri = np.array([self.tri, self.tri, self.tri, self.tri])
        tri[1, :, 2] = -1
        tri[2, :, 0] = -3
        tri[3, :, 2] = .015
        np.testing.assert_array_equal(filter_tri(tri, camera()), [0])
        # A negative denominator reverses a half-space test after projection.
        t = np.array([[-1, 0, 1], [-1, 5, 1], [3, 0, -1]], float)
        self.assertEqual(filter_tri(t[None], camera()).tolist(), [0])
        self.assertGreaterEqual(view.raster(view.camera_xyz(t[None], camera()), 4, 4)[1][1, 1], 0)

    def test_near_cut_is_not_a_mirror_and_uses_original_primitive(self):
        t = np.array([[0., 0., .005], [1., 0., .25], [0., 1., .25]])
        other = np.array([[0., 0., 1.], [8., 0., 1.], [0., 8., 1.]])
        z, ids, weights = view.raster(view.camera_xyz(np.array([other, t]), camera()), 4, 4)
        for y, x in np.ndindex((4, 4)):
            # Exact for this plane: z = 1/200 + (49/200)*(X+Y).
            # On x+y+1 == 4 the third weight is exactly zero.
            from fractions import Fraction
            exact = Fraction(1, 200-49*(x+y+1))
            d, u, v = intersection(t, x+.5, y+.5)
            self.assertAlmostEqual(d, float(exact), places=12)
            if Fraction(1, 100) <= exact < 1 and exact*(x+y+1) <= 1:
                self.assertEqual(ids[y, x], 1)
                self.assertAlmostEqual(float(z[y, x]), d, places=6)
                np.testing.assert_allclose(weights[y, x], [u, v], atol=1e-6)
            else:
                self.assertEqual(ids[y, x], 0)

    def test_clipped_fan_shared_edge_covers_each_permutation(self):
        from itertools import permutations
        t = np.array([[7, 5, 3], [2, 2, 7], [-4, -2, -2]], float)
        for order in permutations(range(3)):
            face = t[list(order)]
            d, u, v = intersection(face, 1.5, 2.5)
            self.assertAlmostEqual(d, 19 / 53, places=12)
            self.assertGreater(min(u, v, 1-u-v), 0.)
            with self.subTest(order=order):
                image, z = evidence.render(face[None], self.color, camera())
                self.assertAlmostEqual(float(z[2, 1]), d, places=6)
                np.testing.assert_array_equal(image[2, 1], self.color[0])

    def test_audit_near_cut_is_per_pixel(self):
        from grid_check import project_scene
        valid = np.ones((4, 4), bool)
        pixels = np.argwhere(valid)
        for z, expected in ((.019999, 0), (.020001, 0), (.02, 16), (.04, 16)):
            tri = np.array([[[0, 0, .015], [1, 0, .015], [0, 1, z]]])
            if expected:
                tri[0, :2, 2] = .02
            with self.subTest(z=z):
                for x, y in pixels:
                    d, _, _ = intersection(tri[0], x+.5, y+.5)
                    if z == .02:  # all three vertices on the closed near plane
                        self.assertAlmostEqual(d, .02, places=14)
                    else:
                        self.assertEqual(d >= .02, bool(expected))
                result = project_scene((tri, np.array([ord("B")]), np.zeros(2)), camera(),
                                       np.zeros((4, 4, 3), "u1"), valid, pixels)
                self.assertEqual(result["footprint"], expected)
                self.assertEqual(result["values"], ("B" if expected else "N") * 16)
                # Generic production views retain their .01 m near plane.
                _, ids, _ = view.raster(view.camera_xyz(tri, camera()), 4, 4)
                self.assertEqual(int((ids >= 0).sum()), 16)

    def test_audit_actual_cut_crossing_and_occlusion(self):
        from grid_check import project_scene
        near = np.array([[0., 0., .015], [.3, 0., .039], [0., .3, .039]])
        far = np.array([[0., 0., .1], [1., 0., .1], [0., 1., .1]])
        points = np.array([(x, y) for y, x in np.ndindex((4, 4))])
        expected = "".join("B" if intersection(near, x+.5, y+.5)[0] >= .02 else "T" for x, y in points)
        self.assertEqual(set(expected), {"B", "T"})
        for pair, labels in (([near, far], "BT"), ([far, near], "TB")):
            result = project_scene((np.array(pair), np.array(list(map(ord, labels))), np.zeros(2)),
                                   camera(), np.zeros((4, 4, 3), "u1"), np.ones((4, 4), bool), points)
            self.assertEqual(result["values"], expected)
