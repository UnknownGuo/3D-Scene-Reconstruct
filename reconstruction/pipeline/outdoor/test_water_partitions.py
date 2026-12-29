"""Measurements in one basin cannot reach across a higher physical crest."""
import unittest

import numpy as np
from scipy import ndimage as nd

from scene_pipeline import water_regions
import test_water_turns as bends
from test_water_regions import plane


class Junctions(unittest.TestCase):
    def test_transverse_arms_at_the_level_of_a_raised_channel(self):
        # T-shaped channel at 4 m, 6 m walls and transverse 4 m arms.
        y, x = np.indices((43, 43))
        channel = ((13 <= y) & (y < 15)) | ((13 <= y) & (20 <= x) & (x < 22))
        rim = nd.binary_dilation(channel, np.ones((3, 3), bool)) & ~channel
        for column, rows in ((18, [2, 6, 9]), (24, [17, 21])):
            for relief in ('high', 'opening', 'missing'):
                wall = (x == column) & ~(rim | channel)
                unknown = np.zeros_like(wall)
                spot = (x == column) & np.isin(y, rows)
                if relief == 'opening':
                    wall = wall & ~spot
                if relief == 'missing':
                    unknown = spot
                z = 6.*rim + 4.*(channel | wall)
                wet = ~(rim | wall)
                labels, levels = bends.Turns.pools(wet, z)
                fixture = plane(np.where(unknown, np.nan, z), good=~unknown)
                with self.subTest(column=column, state=relief):
                    bends.Turns.transformed(self, fixture, labels, levels, unknown)

    def test_level_reference_requires_a_visible_pass_or_incomplete_shoulders(self):
        y, x = np.indices((19, 21))
        top = y < 6
        dam = (y >= 6) & (y < 9)
        arm = (x >= 9) & (x < 12) & (y >= 9)
        water = np.ones_like(top)
        high = arm | dam
        # The upper basin is at the same level as the raised arm.
        # A measured higher transverse dam separates them.
        for seen, high_point, flank in ((True, 6., True), (True, 4., True),
                                        (False, 6., True), (True, 6., False)):
            for datum in (0., -10.):
                z = np.where(dam, high_point, 4.*(top | arm)) + datum
                known = (~dam | seen) & ((x != 8) | flank)
                z[~known] = 0.
                cut = water_regions._above_water(high, water, known, z)
                with self.subTest(offset=datum, known=seen, crest=high_point, flank=flank):
                    self.assertEqual(cut[arm].all(), seen and high_point > 4. and flank)
                    self.assertEqual(cut[arm].any(), seen and high_point > 4. and flank)

    def test_known_step_and_both_slopes_identify_the_same_missing_crest(self):
        y, x = np.indices((25, 25))
        curves = [11 + (y >= 13), 10 + (y >= 10) + (y >= 13) + (y >= 15),
                  np.array([9]*10 + [10, 10, 11, 12, 13] + [14]*10)[y]]
        for i, line in enumerate(curves):
            dam = x == line
            gap = dam & (y == 12)
            side = (y == 13) & (x == 11) & (i == 2)
            for h, state in ((1.75, 'unknown'), (.3, 'unknown'), (0., 'unknown'),
                              (0., 'low'), (0., 'high')):
                for voted in (True, False):
                    marked = dam & ~(gap & (state == 'low'))
                    unknown = gap & (state == 'unknown')
                    z = np.where(marked, 4., h*(x > line))
                    known = ~(unknown | side)
                    vote = ~dam | gap | voted
                    p = plane(np.where(known, z, np.nan), vote, known)
                    p['v'][~vote] = [8, 0, 8, 8, 0, 0, 0, 0]
                    labels, levels = bends.Turns.pools(~marked, z)
                    with self.subTest(shape=i, answer=state, all_votes=voted, h=h):
                        bends.Turns.transformed(self, p, labels, levels, unknown)

    def test_measured_crossing_flanked_by_voids(self):
        y, x = np.indices((25, 25))
        for width in (1, 4):
            # A ripple on the centreline prevents prediction by one long line.
            e = np.floor(11 + .25*np.rint(2*np.sin((y-12)*.48)) + .73)
            dam = (x >= e) & (x < e+width)
            cut = dam & (y == 12)
            side = ((x == e-1) | (x == e+width)) & (y == 12)
            for opened in (False, True):
                wet = ~dam | (opened & cut)
                z = (~wet)*4.
                known = ~side
                p = plane(np.where(known, z, np.nan), good=known)
                labels, levels = bends.Turns.pools(wet, z)
                with self.subTest(width=width, opened=opened):
                    bends.Turns.transformed(self, p, labels, levels)

    def test_turning_crest_never_recruits_a_parallel_margin(self):
        y, x = np.indices((25, 25))
        e = 11 + np.maximum(0, y-12)
        dam = x == e
        side = (abs(y-12) <= 1) & (abs(x-e) == 1)
        z = np.where(dam, 4. + .7*(y % 2 == 0), .3*(x > e))
        p = plane(np.where(side, np.nan, z), good=~side)
        bends.Turns.transformed(self, p, (x < e)+2*(x > e), [0., .3])

    def test_measured_opening_agrees_from_both_directions(self):
        y, x = np.indices((25, 25))
        for sign in (1, -1):
            e = 11 + sign*abs(y-12)
            for width in (2, 3):
                wall = (x >= e) & (x < e+width) & (y != 12)
                missing = (y == 12) & ((x == e-1) | (x == e+width))
                z = np.where(wall, 4.+.7*(y % 2 == 0), 0.)
                p = plane(np.where(missing, np.nan, z), good=~missing)
                with self.subTest(sign=sign, width=width):
                    bends.Turns.transformed(self, p, (~wall).astype(int), [0.])

    def test_crossing_cannot_open_a_remote_straight_segment(self):
        # Check the transverse arm independently of the channel floor.
        from test_water_regions import initial
        from water_guard import screen
        from water_review import check_screen
        y, x = np.indices((43, 43))
        channel = (y >= x//2+10) & (y < x//2+14)
        bank = nd.binary_dilation(channel, np.ones((3, 3), bool)) & ~channel
        arm = (x == 24) & ~(channel | bank)
        z = 4.*(channel | arm) + 6.*bank
        z[26, 25] = z[27, 26] = z[40, 24] = np.nan
        p = plane(z, good=np.isfinite(z))
        raw, info = initial(p)
        result, book = screen(raw, info, p)
        check_screen(result, book, p)
        for w in (raw, result):
            self.assertTrue(w['barrier'][40, 24])
            self.assertTrue(w['un'][40, 24])
            self.assertEqual(w['body'][40, 24], 0)
            left, right = w['body'][40, (23, 25)]
            self.assertGreater(min(left, right), 0)
            self.assertNotEqual(left, right)

    def test_turn_and_unique_diagonal_recover_the_predicted_middle(self):
        from scene_pipeline.water_crests import _hole
        y, x = np.indices((25, 25))
        for slope in (.6, .8):
            e = np.floor(11 + .875 + slope*abs(y-12))
            d = x == e
            gap = d & (y == 12)
            z = np.where(d, 4., 1.75*(x > e))
            with self.subTest(slope=slope):
                p = plane(np.where(gap, np.nan, z), good=~gap)
                bends.Turns.transformed(self, p, (x < e)+2*(x > e), [0., 1.75], gap)
        # Two measured steps over two rows have exactly one midpoint.
        top = x == 11 + np.clip(y-12, -1, 1)
        seen = (y != 12) | (abs(x-11) > 1)
        old = (y == 12) & (x == 12)
        np.testing.assert_array_equal(_hole(top & seen, seen, old), top & ~seen)

    def test_only_a_fully_measured_section_supports_an_opening(self):
        from scene_pipeline.water_crests import _low_pass
        y, x = np.indices((9, 13))
        wall = (y != 4) & (abs(x-6) <= 2)
        z = 4.*wall
        valid = (y != 4) | (abs(x-6) != 3)
        test = (y == 4) & (abs(x-6) == 3)
        self.assertTrue(_low_pass(wall, valid, z)[test].all())
        bad = (x == 8) & (y == 4)
        self.assertFalse(_low_pass(wall, valid & ~bad, z)[test].any())
        self.assertFalse(_low_pass(wall, valid, z + 4.*bad)[test].any())
        partial = wall & ~((x == 8) & (y == 5))
        self.assertFalse(_low_pass(partial, valid, z)[test].any())
