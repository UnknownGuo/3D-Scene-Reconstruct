"""Compare the C evidence and production depth buffers with analytic ray/triangle hits."""
import unittest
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
