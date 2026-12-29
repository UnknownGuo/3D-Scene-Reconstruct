"""Measured ridge sections may change width inside and outside an interruption."""
import unittest

import numpy as np

from scene_pipeline import water_paths as paths
from scene_pipeline.water_pools import footprint
from test_water_paths import surface
from test_water_regions import initial
import test_water_turns
from water_guard import screen
from water_review import check_screen


class Intervals(unittest.TestCase):
    transformed = test_water_turns.Turns.transformed

    def test_distant_widening_keeps_the_supporting_arm(self):
        y, x = np.indices((31, 47))
        d = y-15
        for w, slope, n, phase in ((2, 1.5, 6, .65), (5, 2.5, 2, 0.)):
            edge = 21+np.floor(slope*np.clip(d, -3, 3)+phase)
            reach = np.maximum(-(n//2)-d, d-(n-n//2-1))
            for extra in (reach == 4, reach >= 4):
                width = w+extra
                dam = (x >= edge) & (x < edge+width)
                labels = (x < edge)+2*(x >= edge+width)
                gap = dam & (reach <= 0)
                for all_votes in (False, True):
                    p = surface(4.*dam+1.75*(labels == 2), ~dam, gap, all_votes)
                    self.transformed(p, labels, [0., 1.75], gap)
                actual = dam & ~gap
                self.transformed(surface(actual*4., ~actual, gap & False), (~actual).astype(int), [0.])

    def test_two_disjoint_arms_cannot_vote_for_the_middle(self):
        y, x = np.indices((17, 45))
        stubs = (x >= 12) & (x < 15) & ((abs(y-8) == 2) | (abs(y-8) == 3))
        gap = (x >= 12) & (x < 15) & (abs(y-8) < 2)
        for cols in ((9, 17), (10, 16), (9,), (17,)):
            peaks = stubs | (np.isin(x, cols) & (y > 1) & (y < 7))
            self.assertFalse(paths.missing_ridge(peaks, peaks, ~gap, gap & False, peaks*4.).any())
            self.transformed(surface(4.*peaks, ~peaks, gap), (~peaks).astype(int), [0.])

    def test_changing_width_inside_an_interruption(self):
        y, x = np.indices((31, 51))
        values = np.array([3, 1, 4, 2, 6, 5, 3])
        width = values[y % len(values)]
        edge = 16-y % 2
        # Consecutive runs touch, including at corners.
        self.assertTrue(np.all(edge[1:] <= (edge+width)[:-1]))
        self.assertTrue(np.all(edge[:-1] <= (edge+width)[1:]))
        top = (x >= edge) & (x < edge+width)
        labels = (x < edge)+2*(x >= edge+width)
        for n in (1, 3, 6):
            missing = top & (y >= 12) & (y < 12+n)
            for level in (0., 1.75):
                p = surface(top*(4.+.7*(y % 2))+level*(labels == 2), ~top, missing, True)
                self.transformed(p, labels, [0., level], missing)

    def test_obscured_flank_cannot_swallow_a_measured_pool(self):
        y, x = np.indices((31, 47))
        d = y-15
        for width, n in ((2, 1), (6, 5)):
            edge = 21+np.floor(.75*width*np.minimum(abs(d), 3)+.65)
            dam = (x >= edge) & (x < edge+width)
            void = (dam & (abs(d) <= n//2)) | ((d == 0) & (x == edge-1))
            low, high = (x < edge) & ~void, (x >= edge+width) & ~void
            for level in (0., 1.75):
                p = surface(dam*4.+high*level, ~dam, void)
                first, info = initial(p)
                refined, report = screen(first, info, p)
                check_screen(refined, report, p)
                groups, _, _ = footprint(p, refined)
                for labels in (first['body'], refined['body'], groups):
                    self.assertEqual(len(np.unique(labels[low])), 1)
                    self.assertEqual(len(np.unique(labels[high])), 1)
                    self.assertEqual(len(set(labels[low]) | set(labels[high]) | {0}), 3)
                for water in (first, refined):
                    np.testing.assert_array_equal(water['level'][low], 0.)
                    np.testing.assert_array_equal(water['level'][high], level)

    def test_real_low_crossing_between_voids_survives(self):
        y, x = np.indices((25, 25))
        for width in (2, 5):
            x0 = 11+np.floor(abs(y-12)*.5)
            dam = (x >= x0) & (x < x0+width) & (y != 12)
            gap = (y == 12) & ((x == x0-1) | (x == x0+width))
            p = surface(dam*4., ~dam, gap, True)
            self.transformed(p, (~dam).astype(int), [0.])



class Evidence(unittest.TestCase):
    def test_one_full_arm_one_short_terminal_across_a_steep_gap(self):
        y, x = np.indices((19, 87))
        edge = 41+2*np.clip(y-10, -5, 6)
        band = (x >= edge) & (x < edge+2)
        gap = band & ((y == 8) | (y == 9))
        peaks = band & ~gap & (y < 11)
        for axis in (0, 1):
            ridge = np.flip(peaks, axis)
            missing = np.flip(gap, axis)
            cuts = paths.missing_ridge(ridge, ridge, ~missing, gap & False, ridge*4.)
            np.testing.assert_array_equal(cuts, missing)

    def test_lateral_contact_without_a_measured_arm_is_not_a_section(self):
        y, x = np.indices((17, 45))
        stubs = (x >= 12) & (x < 14) & ((abs(y-8) == 2) | (abs(y-8) == 3))
        peaks = stubs | ((x == 9) & (y > 1) & (y < 7))
        gap = (abs(y-8) < 2) & (x >= 12-2*(y == 7)) & (x < 14)
        for axis in (0, 1):
            ridge = np.flip(peaks, axis)
            missing = np.flip(gap, axis)
            cuts = paths.missing_ridge(ridge, ridge, ~missing, gap & False, ridge*4.)
            self.assertFalse(cuts.any())

    def test_unequal_runs_require_a_measured_chain_in_consecutive_rows(self):
        y, x = np.indices((15, 25))
        a = (y >= 4) & (y <= 8)
        left = np.array([0]*4+[3, 8, 9, 14, 16]+[0]*6)
        right = np.array([0]*4+[7, 8, 13, 15, 17]+[0]*6)
        peaks = a & (x >= left[y]) & (x <= right[y])
        np.testing.assert_array_equal(paths._measured_arms(peaks, 5), peaks)
        for cut in (4, 5, 6, 7, 8):
            self.assertFalse(paths._measured_arms(peaks & (y != cut), 5).any())
        self.assertFalse(paths._measured_arms(peaks & ~((x == 13) & (y == 6)), 5).any())

    def test_limit_on_interruption_is_between_measured_sections(self):
        y, x = np.indices((19, 19))
        edge = 2+y//2
        band = (x >= edge) & (x < edge+1+y % 4)
        for n in (1, 5, 6, 7):
            gap = band & (y >= 6) & (y < 6+n)
            arms = band & ~gap
            np.testing.assert_array_equal(paths._spanning(gap, arms), gap & (n <= 6))
            self.assertFalse(paths._spanning(gap, arms & (y < 6)).any())

    def test_distinct_interrupted_sections_keep_the_middle_water(self):
        y, x = np.indices((47, 61))
        line = 18+np.minimum(abs(y-23), 5)
        width = 2+(y != 23)
        for spacing in (3, 6):
            left = (x >= line) & (x < line+width)
            right = (x >= line+width+spacing) & (x < line+2*width+spacing)
            gap = (left | right) & (y == 23)
            for opened in (False, True):
                dam = (left & ~(gap & opened)) | right
                z = 5.*dam+1.75*(x >= line+2*width+spacing)
                miss = gap & dam
                labels, levels = test_water_turns.Turns.pools(~dam, z)
                self.assertEqual(len(levels), 2 if opened else 3)
                p = surface(z, ~dam, miss, True)
                test_water_turns.Turns.transformed(self, p, labels, levels, miss)

    def test_real_pass_at_a_shifted_peak_does_not_move_to_either_flank(self):
        y, x = np.indices((25, 25))
        for sign in (1, -1):
            origin = 11+sign*abs(y-12)
            dam = (x >= origin) & (x < origin+3) & (y != 12)
            gap = (y == 12) & ((x == origin-1) | (x == origin+3))
            p = surface(dam*4., ~dam, gap)
            test_water_turns.Turns.transformed(self, p, (~dam).astype(int), [0.])
