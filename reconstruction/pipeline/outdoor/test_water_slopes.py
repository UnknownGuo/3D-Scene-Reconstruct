"""Exposed slopes with a false strip of water votes crossing the entire dam."""
import unittest
import numpy as np

from test_water_regions import initial, plane
from water_guard import screen


class Slopes(unittest.TestCase):
    def test_measured_sloping_dam_not_a_staircase_channel(self):
        y, x = np.indices((80, 132))
        a, b = x < 60, x >= 72
        dry = ~(a | b)
        z = np.maximum(np.where(a | (x < 62), 12., 10.),
                       12.8 - np.maximum(0., np.maximum(61.5-x, x-63.5))/3.)
        rng = np.random.default_rng(731)
        z[~dry] += rng.uniform(-.8, .8, (~dry).sum())
        valid = dry | (rng.random(z.shape) >= .45)
        for size in (2, 3):
            vote = ~dry | ((y >= 35) & (y < 35+size))
            for offset in (0., -.001, -.01, .01):
                measured = z + offset * (dry & vote)
                for k in range(4):
                    with self.subTest(size=size, k=k, offset=offset):
                        p = plane(*(np.rot90(t, k) for t in (measured, vote, valid)))
                        c, r = initial(p)
                        for g, info in ((c, r), screen(c, r, p)):
                            self.assertEqual(len(info['bodies']), 2)
                            self.assertFalse(g['w'][np.rot90(dry, k)].any())
                            for side, truth in ((a, 12.), (b, 10.)):
                                use = np.rot90(side, k) & (g['w'] > 0)
                                self.assertEqual(len(np.unique(g['body'][use])), 1)
                                self.assertLessEqual(np.max(abs(g['level'][use]-truth)), .05)
                            self.assertEqual(info['cells'] + sum(row['cells'] for row in info['rejected']),
                                             int(vote.sum()))

    def test_slope_crossing_with_one_missing_profile_sample(self):
        y, x = np.indices((30, 52))
        a, b = x < 20, x >= 32
        dry = ~(a | b)
        z = np.maximum(np.where(x < 22, 12., 10.),
                       12.8 - np.maximum(0., np.maximum(21.5-x, x-23.5))/3.)
        for width in (2, 3):
            vote = ~dry | ((y >= 12) & (y < 12+width))
            for row in (11, 12, 12+width):
                with self.subTest(row=row, width=width):
                    valid = (x != 23) | (y != row)
                    p = plane(z, vote, valid)
                    c, r = initial(p)
                    for g, info in ((c, r), screen(c, r, p)):
                        self.assertEqual(len(info['bodies']), 2)
                        np.testing.assert_array_equal(g['w'] > 0, ~dry)
                        np.testing.assert_array_equal(g['level'][a], 12.)
                        np.testing.assert_array_equal(g['level'][b], 10.)
