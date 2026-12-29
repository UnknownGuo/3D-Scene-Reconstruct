"""A supported channel, an unseen apex, a real low pass and an uneven summit."""
import unittest

import numpy as np

import test_water_crests as crests
from test_water_regions import plane


class Turns(unittest.TestCase):
    def transformed(self, p, expected, levels, unknown=None):
        if unknown is None:
            unknown = np.zeros_like(expected, bool)
        for turn in range(4):
            for direction in (-1, 1):
                def orient(grid):
                    return np.rot90(grid[:, ::direction], turn)
                with self.subTest(turn=turn, direction=direction):
                    view = {k:orient(value) for k, value in p.items()}
                    crests.Crests.check_grids(self, view, orient(expected), levels, orient(unknown))

    def test_measured_corner_does_not_inherit_an_exterior_gap(self):
        y, x = np.indices((25, 25))
        channel = ((x >= 12) & (x < 14) & (y < 17)) | ((y >= 15) & (y < 17) & (x >= 12))
        outside = (x < 11) | (y >= 18)
        far = (x >= 15) & (y < 14)
        tip = (y == 17) & (x == 13)
        wet = outside | channel | far
        good = ~((y == 18) & (x == 13))
        for opened in (False, True):
            with self.subTest(opened=opened):
                h = 0. if opened else 3.5
                z = np.where(wet | (opened & tip), h*channel, 6.)
                p = plane(np.where(good, z, np.nan), wet | tip, good)
                p['v'][~(wet | tip)] = [8, 0, 8, 8, 0, 0, 0, 0]
                if opened:
                    self.transformed(p, (outside | channel | tip) + 2*far, [0., 0.])
                else:
                    self.transformed(p, outside + 2*channel + 3*far, [0., h, 0.])

    def test_v_shaped_missing_tip_and_open_spillway(self):
        y, x = np.indices((25, 25))
        line = 11 + abs(y-12)//2
        tip = (y == 12) & (x == line)
        side = (abs(y-12) <= 1) & (x == 12)
        for h, state in ((1.75, 'high'), (1.75, 'void'), (0., 'void'), (0., 'low')):
            with self.subTest(h=h, tip=state):
                gap = tip & (state == 'void')
                good = ~(side | gap)
                dam = (x == line) & ~(tip & (state == 'low'))
                z = np.where(dam, 4., h*(x > line))
                p = plane(np.where(good, z, np.nan), good=good)
                if state == 'low':
                    self.transformed(p, (~dam).astype(int), [0.])
                else:
                    self.transformed(p, (x < line) + 2*(x > line), [0., h], gap)

    def test_longitudinal_notch_needs_a_real_floor(self):
        y, x = np.indices((25, 25))
        dam = (x >= 10) & (x <= 12)
        z = np.where(dam, 4., 1.75*(x > 12))
        z[(13, 19, 19, 23), (10, 10, 12, 12)] = 4.6
        z[(15, 17, 18, 20, 23), (14, 9, 9, 14, 13)] = np.nan
        self.transformed(plane(z, good=np.isfinite(z)), (x < 10) + 2*(x > 12), [0., 1.75])

    def test_verified_width_does_not_skip_sideways_past_a_full_opening(self):
        from scene_pipeline.water_crests import _location
        # A measured low forbids a missing one-pixel crest from
        # moving next door. It cannot rule out both columns of a pair.
        a = np.zeros((1, 7), float)
        valid = np.ones_like(a, bool)
        valid[0, 2] = False
        self.assertIsNone(_location(a, valid, 0, 4., 3, 2, 1, 1))
        valid[0, 1] = False
        opt = _location(a, valid, 0, 4., 2, 1, 2, 1)
        self.assertIsNotNone(opt)
        self.assertEqual(opt[1:3], (1, 3))

    def test_oblique_opening_and_uneven_turn_do_not_use_the_same_gap(self):
        y, x = np.indices((25, 25))
        for side in (0, 1):
            line = 11 + np.rint(.9*np.sin(y-12))
            dam = x == line
            missing = ((abs(x-line) == 1) & (abs(y-12) <= side)) | (dam & (y == 12))
            h = np.where(dam, 4. + .7*(y % 2 == 0), .3*(x > line))
            self.transformed(plane(np.where(missing, np.nan, h), good=~missing),
                             (x < line) + 2*(x > line), [0., .3], dam & missing)
        for slope in ((y-12)//4, abs(y-12)//4, abs(y-12)):
            line = 11 + slope
            dam = (x == line) & (y != 12)
            missing = (abs(x-line) == 1) & (y == 12)
            h = np.where(dam, 4. + .7*(y % 2 == 0), 0.)
            self.transformed(plane(np.where(missing, np.nan, h), good=~missing),
                             (~dam).astype(int), [0.])

    @staticmethod
    def pools(wet, level):
        # Draw before dropping any samples. The same rectangles and
        # incidence rules define truth for all orientations.
        from collections import deque
        labels = np.zeros(wet.shape, int)
        levels = []
        for cell in zip(*np.nonzero(wet)):
            if labels[cell]:
                continue
            queue = deque([cell])
            levels.append(level[cell])
            while queue:
                r, c = queue.popleft()
                if labels[r, c]:
                    continue
                labels[r, c] = len(levels)
                for u, v in ((r-1,c), (r+1,c), (r,c-1), (r,c+1)):
                    if 0 <= u < len(wet) and 0 <= v < wet.shape[1] and wet[u, v]:
                        queue.append((u, v))
        return labels, levels

    def test_measured_bends_with_an_adjacent_branch(self):
        from scipy import ndimage as nd
        y, x = np.indices((43, 43))
        down = (x >= 20) & (x < 22) & (y >= 13) & (y < 31)
        upper = (x < 22) & (y >= 13) & (y < 15)
        lower = (x >= 20) & (y >= 29) & (y < 31)
        hook = (((x >= 13) & (x < 15) & (y < 22)) |
                ((x >= 29) & (x < 31) & (y < 22) & (y >= 7)) |
                ((x >= 13) & (x < 31) & (y >= 20) & (y < 22)))
        graded = (y >= x//2+10) & (y < x//2+14)
        for channel, h, voids in ((hook, 4., [(30,24), (22,24), (22,26)]),
                                  (graded, 4., [(15,11), (16,11), (17,11)]),
                                  (down | upper | lower, 3.5, [(32,20)])):
            rim = nd.binary_dilation(channel, np.ones((3, 3), bool)) & ~channel
            arm = (x == 24) & ~(channel | rim)
            wet = ~(rim | arm)
            z = h*channel + 6.*rim + 4.*arm
            expected, levels = self.pools(wet, z)
            for cell in voids:
                z[cell] = np.nan
            self.transformed(plane(z, good=np.isfinite(z)), expected, levels, ~wet & ~np.isfinite(z))

    def test_missing_section_cannot_merge_measured_pools(self):
        from test_water_regions import initial
        from water_guard import screen
        from water_review import check_screen
        y, x = np.indices((33, 37))
        direction = np.random.default_rng(127).integers(-1, 2, size=len(y))
        line = 16 + np.clip(np.cumsum(direction), -6, 6)[y]
        dam = x == line
        missing = ((abs(x-line) == 1) & (abs(y-16) <= 1)) | (dam & (y == 16))
        z = np.where(dam, 4. + .8*(y % 2), 1.75*(x > line))
        p = plane(np.where(missing, np.nan, z), good=~missing)
        raw, book = initial(p)
        guarded, log = screen(raw, book, p)
        for grid in (raw, guarded):
            self.assertFalse((grid['w'][dam] > 0).any())
            self.assertTrue((grid['w'][~dam & ~missing] > 0).all())
            self.assertTrue(grid['barrier'][dam & missing].all())
            left, right = grid['body'][0, 0], grid['body'][0, -1]
            self.assertNotEqual(left, right)
            for side, key, h in ((x < line, left, 0.), (x > line, right, 1.75)):
                selected = side & (grid['w'] > 0)
                np.testing.assert_array_equal(grid['body'][selected], key)
                np.testing.assert_array_equal(grid['level'][selected], h)
        check_screen(guarded, log, p)

    def test_an_unvoted_wall_does_not_overwrite_the_observed_bend(self):
        from scipy import ndimage as nd
        from test_water_regions import initial
        from water_guard import screen
        y, x = np.indices((43, 43))
        channel = ((((x >= 13) & (x < 15)) | ((x >= 29) & (x < 31))) & (y < 22))
        channel |= (x >= 13) & (x < 31) & (y >= 20) & (y < 22)
        wall = nd.binary_dilation(channel, np.ones((3, 3), bool)) & ~channel
        branch = (x == 24) & ~(wall | channel)
        wet = ~(wall | branch)
        missing = ((x == 30) & np.isin(y, [7, 9, 13, 14])) | ((x == 29) & np.isin(y, [12, 13]))
        votes = wet | ((y == 0) & branch)
        z = np.where(missing, np.nan, 4.*(channel | branch) + 6.*wall)
        p = plane(z, votes, ~missing)
        p['v'][~votes] = [8, 0, 8, 8, 0, 0, 0, 0]
        raw, log = initial(p)
        for grid in (raw, screen(raw, log, p)[0]):
            observed = ~missing & channel
            self.assertTrue((grid['w'][observed] > 0).all())
            self.assertFalse((grid['w'][~wet] > 0).any())
            np.testing.assert_array_equal(grid['level'][observed], 4.)
