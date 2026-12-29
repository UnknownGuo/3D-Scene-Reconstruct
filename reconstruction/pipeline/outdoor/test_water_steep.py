"""Section width is a bound on diagonal contact, independent of scan order."""
import unittest

import numpy as np

from scene_pipeline import water_paths as paths
from test_water_paths import surface
import test_water_turns


class Steep(unittest.TestCase):
    def test_single_section_and_long_gaps_at_the_tip_of_a_turn(self):
        y, x = np.indices((31, 47))
        d = y-15
        for width, slope, phase, n, line in (
                (2, 1.5, .65, 1, abs(d)), (2, 2., 0., 2, abs(d)),
                (2, 1.5, .65, 3, abs(d)), (2, 1.5, .65, 5, d),
                (4, 3., 0., 6, abs(d)), (6, 6., 0., 6, d)):
            with self.subTest(width=width, slope=slope, length=n):
                edge = 21+np.floor(slope*np.clip(line, -3, 3)+phase)
                dam = (x >= edge) & (x < edge+width)
                labels = (x < edge)+2*(x >= edge+width)
                gap = dam & (d >= -(n//2)) & (d < n-n//2)
                z = dam*4.+1.75*(labels == 2)
                p = surface(z, ~dam, gap)
                test_water_turns.Turns.transformed(self, p, labels, [0., 1.75], gap)

    def test_measured_opening_and_observed_turn_with_same_votes(self):
        y, x = np.indices((31, 47))
        d = y-15
        for width, slope, n in ((1, .4, 1), (2, 1.5, 1), (6, 6., 6)):
            edge = 21+np.floor(slope*np.minimum(abs(d), 3)+.65)
            dam = (x >= edge) & (x < edge+width)
            gap = dam & (d >= -(n//2)) & (d < n-n//2)
            labels = (x < edge)+2*(x >= edge+width)
            for state in ('held', 'observed', 'open'):
                with self.subTest(width=width, state=state):
                    missing = gap & (state == 'held')
                    top = dam & ~(gap & (state == 'open'))
                    p = surface(top*(4.+.75*(y % 2)), ~dam | gap, missing, True)
                    expected = (~top).astype(int) if state == 'open' else labels
                    heights = [0.] if state == 'open' else [0., 0.]
                    test_water_turns.Turns.transformed(self, p, expected, heights, missing)

    def test_one_sided_displacement_needs_matching_turns(self):
        y, x = np.indices((13, 35))
        for width in range(1, 7):
            for sign in (-1, 1):
                a = (y == 5) & (x == 17+sign*width)
                b = (y == 7) & (x == 17+sign*width)
                upper = (y == 4) & (x == 17+2*sign*width)
                lower = (y == 8) & (x == 17+2*sign*width)
                across = (y == 7) & (x == 17-sign*width)
                missed = (y == 7) & (x == 17-sign*(width+1))
                for peaks, expected in ((a | b, False), (a | b | upper, False),
                                        (a | b | lower, False), (a | b | upper | lower, True),
                                        (a | across, True), (a | missed, False)):
                    self.assertEqual(bool(paths._isolated(peaks, width)[6, 17]), expected)

    def test_follow_measured_support_through_exact_sections_only(self):
        y, x = np.indices((17, 61))
        for width in range(2, 7):
            for sign in (-1, 1):
                anchor = (y == 1) & (x == 6)
                run = (x == 6+(y-1)*width) & (y > 1) & (y <= 9)
                for broken in (False, True):
                    seen = run & ~((y == 4) & broken)
                    claimed = paths._anchored(anchor[::sign], seen[::sign], width)[::sign]
                    expected = run & (y <= (3 if broken else 7))
                    np.testing.assert_array_equal(claimed, expected)
                    self.assertFalse(paths._anchored(anchor, run, width-1).any())
                self.assertFalse(paths._anchored(anchor & False, run, width).any())

    def test_measured_arms_cannot_borrow_a_more_distant_wide_run(self):
        y, x = np.indices((17, 51))
        void = (y == 8) & (x >= 20) & (x < 23)
        # The same off-centre row on each side, without a second
        # turning step, needs independently sustained runs on both sides.
        for upper, lower in ((5, 5), (4, 5), (5, 4)):
            band = (x >= 23) & (x < 26)
            peaks = band & (((y < 8) & (y >= 8-upper)) | ((y > 8) & (y <= 8+lower)))
            peaks |= (x >= 39) & (x < 42)
            held = paths.missing_ridge(peaks, peaks, ~void, void & False, peaks*4.)
            np.testing.assert_array_equal(held, void & (upper == lower))

    def test_prefer_previous_path_when_more_than_one_section_is_empty(self):
        y, x = np.indices((17, 19))
        for width in range(1, 5):
            rows = (y >= 7) & (y <= 9)
            peaks = (x >= 7) & (x < 7+width) & ~rows
            gap = rows & (x >= 6) & (x < 8+width)
            for offset in (-1, 0, 1):
                before = gap & (x >= 7+offset) & (x < 7+offset+width)
                after = paths.missing_ridge(peaks, peaks, ~gap, before, peaks*4.)
                np.testing.assert_array_equal(after, before)

    def test_prior_support_cannot_be_borrowed_from_one_remote_flank(self):
        y, x = np.indices((17, 45))
        stubs = (x >= 12) & (x < 15) & ((abs(y-8) == 2) | (abs(y-8) == 3))
        gap = (x >= 12) & (x < 15) & (abs(y-8) < 2)
        for col in (7, 9, 17, 19):
            ridge = stubs | ((x == col) & (y > 1) & (y < 7))
            for step in (1, -1):
                crest = ridge[:, ::step]
                held = paths.missing_ridge(crest, crest, ~gap[:, ::step], gap & False, crest*4.)
                self.assertFalse(held.any())

    def test_steep_sections_without_a_vertical_chain_of_peak_cells(self):
        y, x = np.indices((17, 122))
        for width in range(2, 7):
            left = 4+y*width
            band = (x >= left) & (x < left+width)
            void = band & (y >= 7) & (y <= 9)
            peaks = band & ~void
            held = paths.missing_ridge(peaks, peaks, ~void, void & False, peaks*4.)
            np.testing.assert_array_equal(held, void)
