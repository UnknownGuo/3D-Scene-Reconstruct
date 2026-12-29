"""Analytic ridge paths. The water oracle is drawn before deleting any samples."""
from functools import lru_cache
import unittest

import numpy as np

from coreio import X, load, save, sha
from test_water_regions import plane
import test_water_turns
import water_consensus
import water_guard


def surface(z, wet, missing, all_votes=False):
    votes = wet | missing | all_votes
    p = plane(np.where(missing, np.nan, z), votes, ~missing)
    p['v'][~votes] = [8, 0, 8, 8, 0, 0, 0, 0]
    return p


class Paths(unittest.TestCase):
    def grids(self, p, labels, heights, missing):
        test_water_turns.Turns.transformed(self, p, labels, heights, missing & (labels == 0))

    def test_turns_with_two_missing_cross_sections_and_a_measured_opening(self):
        for shape, mid in (((25, 25), 12), ((29, 31), 10)):
            y, x = np.indices(shape)
            d = abs(y-mid)
            edge = 11 + (d-(d >= 2) if mid == 12 else (70*d+34)//100)
            for all_votes in (False, True):
                for state in ('gap', 'open', 'restored'):
                    with self.subTest(shape=shape, votes=all_votes, state=state):
                        opening = (state == 'open') & (y == mid)
                        crest = (x == edge) & ~opening
                        gap = crest & (y >= mid) & (y <= mid+1) & (state != 'restored')
                        high = 0. if state == 'open' else 1.75
                        z = np.where(crest, 4., high*(x > edge))
                        p = surface(z, ~crest, gap, all_votes)
                        if state == 'open':
                            self.grids(p, (~crest).astype(int), [0.], gap)
                        else:
                            self.grids(p, (x < edge)+2*(x > edge), [0., high], gap)

    def test_missing_sample_on_rational_slopes_and_at_the_array_limit(self):
        y, x = np.indices((25, 25))
        for j, s, k, offset, row in ((1, 8, 3, 13, 1), (9, 11, 9, 5, 22), (1, 11, 6, 8, 16),
                                     (5, 16, 2, 8, 2), (10, 13, 3, 14, 22), (2, 9, 3, 11, 24),
                                     (5, 16, 9, 5, 0), (8, 13, 8, 10, 11)):
            with self.subTest(slope=(j, s), phase=k, row=row):
                edge = offset + ((y-12)*j+k)//s
                labels = (x < edge)+2*(x > edge)
                gap = (x == edge) & (y == row)
                z = 4.*(labels == 0)+.30*(labels == 2)
                self.grids(surface(z, labels > 0, gap, True), labels, [0., .30], gap)

    def test_parallel_bends_do_not_compete_across_measured_water(self):
        y, x = np.indices((41, 54))
        for width, channel, length, k, shift, h in (
                (1, 2, 1, 7, 0, 0.), (1, 8, 2, 5, 0, 1.75), (1, 3, 5, 7, 1, 1.75),
                (2, 2, 5, 10, 2, 0.), (3, 4, 3, 7, 0, 1.75)):
            with self.subTest(width=width, gap=length, channel=channel, shift=shift, level=h):
                a = 12+k*abs(y-20)//10
                b = a+width+channel
                first = (x >= a) & (x < a+width)
                second = (x >= b) & (x < b+width)
                labels = (x < a)+2*((x >= a+width) & (x < b))+3*(x >= b+width)
                z = 4.*first+5.*second+h*(labels == 2)
                gap = first & (y >= 20) & (y < 20+length)
                gap |= second & (y+shift >= 20) & (y+shift < 20+length-bool(shift))
                self.grids(surface(z, labels > 0, gap), labels, [0., h, 0.], gap)

    def test_a_continuation_next_to_a_missing_shoulder(self):
        y, x = np.indices((29, 31))
        edge = 13+(((y >= 6) & (y < 12)) | ((y >= 19) & (y < 25)))
        labels = (x < edge)+2*(x > edge)
        gap = ((y == 16) & (x == 13)) | (((y == 18) | (y == 19)) & (x == 14))
        self.grids(surface(4.*(x == edge), labels > 0, gap), labels, [0., 0.], gap)

    def test_a_floor_beside_an_uneven_missing_peak(self):
        y, x = np.indices((25, 25))
        edge = 11+abs(y-12)
        labels = (x < edge)+2*(x > edge)
        gap = ((abs(y-12) <= 1) & (abs(x-edge) == 1)) | ((y == 12) & (x == edge))
        z = (4.+.7*(y % 2 == 0))*(x == edge)+1.75*(x > edge)
        self.grids(surface(z, labels > 0, gap), labels, [0., 1.75], gap)

    def test_clipped_ridge_with_unseen_flanks_at_the_last_section(self):
        y, x = np.indices((37, 41))
        edge = (14530-913*(y-18))//1000
        labels = (x < edge)+2*(x >= edge+3)
        missing = (y == 0) & ((x == edge-1) | (x == edge+3))
        z = 4.*(labels == 0)+.30*(labels == 2)
        self.grids(surface(z, labels > 0, missing, True), labels, [0., .30], missing)

    def test_complete_oblique_sections_can_shift_by_their_width(self):
        y, x = np.indices((29, 31))
        for width, mid, amplitude, phase, n, h in (
                (3, 8, 1.963, .9885, 2, 1.75), (3, 13, 1.95, .094, 2, .30),
                (2, 13, 1.7975, .0013, 2, .30), (2, 11, 1.9945, .057, 4, 0.)):
            edge = np.floor(13+amplitude*np.sin(.6*(y-mid))+phase).astype(int)
            self.assertLessEqual(abs(np.diff(edge[:, 0])).max(), width)
            labels = (x < edge)+2*(x >= edge+width)
            first = mid if mid == 13 and width == 2 else mid-n//2
            missing = (labels == 0) & (y >= first) & (y < first+n)
            for rolling in (True, False):
                with self.subTest(width=width, location=mid, varying=rolling):
                    z = (4.+.75*rolling*(y % 2 == 1))*(labels == 0)+h*(labels == 2)
                    self.grids(surface(z, labels > 0, missing, width == 3 and h > 1),
                               labels, [0., h], missing)

    def test_skipped_or_outdated_solver_requires_a_new_screen_and_projection(self):
        import test_water_lineage
        sample = test_water_lineage.SharedSurvey()
        self.addCleanup(sample.doCleanups)
        sample.setUp()
        fname = 'scene_pipeline/water_paths.py'
        self.assertTrue((X/fname).is_file())
        digest = sha(X/fname)
        self.assertEqual(water_consensus.drivers().get(fname), digest)
        file = sample.middle/'variant.json'
        record = load(file)
        self.assertEqual(record.get('paths'), digest)
        save(file, dict(record, paths='old'))
        with self.assertRaises(ValueError):
            water_guard._screened_map(sample.final/'map')


class Sections(unittest.TestCase):
    def test_nearest_supported_section_has_the_minimum_cost_on_that_row(self):
        from scene_pipeline import water_paths as paths

        for k in range(24):
            width = 1 if k < 12 else 2+k % 5
            rng = np.random.default_rng(192+k)
            score = rng.random((15, 13))
            source = score < .13
            void = (score >= .13) & (score < .88)
            penalty = rng.integers(0, 7, score.shape, dtype=np.int16)*8*width
            distance, cost = paths._reach(source, void, penalty, width)

            @lru_cache(None)
            def best(i, j):
                if not 0 <= j < score.shape[1] or i < 0:
                    return None
                if source[i, j]:
                    return 0, 0
                if not void[i, j]:
                    return None
                options = []
                for offset in range(-width, width+1):
                    prev = best(i-1, j+offset)
                    if prev and prev[0] < 6:
                        options.append((prev[0]+1, prev[1]+int(penalty[i, j])+abs(offset)))
                return min(options, default=None)

            for i, j in np.ndindex(score.shape):
                optimum = best(i, j)
                if source[i, j] or optimum is None:
                    self.assertEqual(distance[i, j], 0)
                else:
                    self.assertEqual((int(distance[i, j]), int(cost[i, j])), optimum)

    def test_a_known_section_outweighs_lateral_motion_without_crossing_a_lane(self):
        from scene_pipeline import water_paths as paths

        y, x = np.indices((11, 14))
        gap = (y >= 4) & (y < 7)
        wall = ((x == 4) | (x == 8)) & ~gap
        void = gap & ((abs(x-4) <= 1) | (abs(x-8) <= 1))
        for fingers in ((3,), (3, 5)):
            reuse = np.isin(x, fingers) & gap
            price = np.where(reuse, 0, 8).astype(np.int16)
            selected = paths._links(wall, wall, void, void, price)
            expected = reuse | ((x == 8) & gap)
            np.testing.assert_array_equal(selected, expected)
            # The low cell at the full row removes the corresponding path.
            cut = void & ~((y == 5) & (x > 6))
            result = paths._links(wall, wall, cut, cut, price)
            np.testing.assert_array_equal(result, reuse)

    def test_run_starts_and_wide_unobserved_sections(self):
        from scene_pipeline import water_paths as paths

        y, x = np.indices((15, 17))
        width = y//2
        row = np.where(y % 2 == 0, 0, 17-width)
        band = (x >= row) & (x < row+width)
        expected = np.where((x == row) & (width <= 6), width, 0)
        np.testing.assert_array_equal(paths._starts(band), expected)
        for count in (2, 4, 6, 7):
            void = (x == 8) & (y >= 4) & (y < 4+count)
            wall = (x == 8) & ~void
            mask = paths._links(wall, wall, void, void, np.zeros_like(x, np.int16))
            np.testing.assert_array_equal(mask, void & (count <= 6))

    def test_a_short_observed_pair_cannot_continue_an_isolated_peak(self):
        from scene_pipeline import water_paths as paths

        y, x = np.indices((11, 13))
        mid = (y == 5) & (x == 6)
        for mode in ('aligned', 'crossing', 'bend', 'pair', 'single'):
            top, bottom = {'aligned': (6, 6), 'crossing': (5, 7), 'bend': (7, 7),
                           'pair': (7, 7), 'single': (6, 0)}[mode]
            ridge = ((y == 4) & (x == top)) | ((y == 6) & (x == bottom))
            if mode == 'bend':
                ridge |= (abs(y-5) == 2) & (x == 8)
            self.assertEqual(bool(paths._isolated(ridge)[mid][0]), mode in ('aligned', 'crossing', 'bend'))
        for width in (1, 3):
            for offset in (-2, -1, width, width+1):
                seen = ~((y == 5) & (x == 6+offset))
                self.assertFalse(paths._flanks(mid, seen, width)[mid][0])
            np.testing.assert_array_equal(paths._flanks(mid, ~mid, width), mid)

    def test_only_a_full_opening_can_separate_the_missing_tip_from_the_far_end(self):
        from scene_pipeline import water_paths as paths

        y, x = np.indices((13, 17))
        sample = (y == 5) & (x == 8)
        near = (y == 4) & (x == 9)
        far = (y == 7) & (x == 10)
        low = (y == 6) & (x == 8)
        for direction in (1, -1):
            for top, bottom, flat, seen in (
                    (True, True, True, True), (True, True, False, True), (False, True, True, True),
                    (True, False, True, True), (True, True, True, False)):
                measured = (near & top) | (far & bottom)
                pred = paths._above_opening(measured[::direction], sample[::direction] & seen,
                                            low[::direction] & flat)
                expected = sample & (top and bottom and flat and seen)
                np.testing.assert_array_equal(pred[::direction], expected)

    def test_a_steep_chain_may_touch_diagonally_but_must_not_jump_a_cell(self):
        from scene_pipeline import water_paths as paths

        y, x = np.indices((13, 39))
        for width in (1, 2, 3):
            band = x == width*y
            for allowed in range(1, width+1):
                connected = paths._sustained(band, allowed)
                np.testing.assert_array_equal(connected, band & (allowed == width))

    def test_local_measured_chain_must_span_two_radii_with_a_shared_centre(self):
        from scene_pipeline import water_paths as paths

        y, x = np.indices((17, 33))
        void = (x == 7) & (y >= 7) & (y <= 9)
        for size in (2, 4, 5, 6):
            for other in (False, True):
                with self.subTest(support=size, unrelated_ridge=other):
                    left = (x == 7) & (y >= 7-size) & (y < 7)
                    right = (x == 7) & (y >= 10) & (y < 12)
                    distant = (x == 26) & (y >= 3) & (y <= 8)
                    peaks = left | right | (distant & other)
                    empty = np.zeros_like(peaks)
                    result = paths.missing_ridge(peaks, empty, ~void, empty, peaks*4.)
                    np.testing.assert_array_equal(result, void & (size >= 5))
