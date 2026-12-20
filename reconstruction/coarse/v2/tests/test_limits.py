"""Unknown space must remain outside every proposed building, including courtyard holes."""

from unittest import TestCase
from shapely.geometry import box
import numpy as np
from common import Grid, components
from terrain import interior
from limit_mass import cut, excluded


class LimitTests(TestCase):
    def setUp(self):
        self.g = Grid(dict(x0=-1.5, y0=-2.0, nx=6, ny=6, step=0.5))
        self.valid = np.ones(self.g.shape, bool)

    def test_unmodified(self):
        p = box(-1.2, -1.8, 1.4, 0.4)
        self.assertIs(cut(p, excluded(self.g, self.valid, p)), p)

    def test_missing_cell_in_interior(self):
        self.valid[3, 2] = False
        p = box(-1.2, -1.8, 1.4, 0.4)
        q = cut(p, excluded(self.g, self.valid, p))
        self.assertEqual(len(q.interiors), 1)
        self.assertTrue(q.within(p))
        self.assertAlmostEqual(q.area, p.area - 0.25, delta=0.001)
        a = interior(self.g, [q])
        b = interior(self.g, [p])
        np.testing.assert_equal(a, b & self.valid)

    def test_two_components_both_kept(self):
        self.valid[:, 3] = False
        p = box(-1.2, -1.8, 1.4, 0.4)
        q = cut(p, excluded(self.g, self.valid, p))
        self.assertEqual(len(components(q)), 2)
        np.testing.assert_equal(
            interior(self.g, [q]), interior(self.g, [p]) & self.valid
        )

    def test_outside_not_accepted(self):
        p = box(1.0, -1.2, 1.85, -0.1)
        q = cut(p, excluded(self.g, self.valid, p))
        self.assertTrue(q.bounds[2] <= 1.5)
        p = box(1.6, -1.2, 1.85, -0.1)
        with self.assertRaisesRegex(ValueError, "no supported"):
            cut(p, excluded(self.g, self.valid, p))
