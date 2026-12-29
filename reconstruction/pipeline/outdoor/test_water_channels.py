"""Rows with high water can be valley floors even when higher than nearby land."""
import unittest

import numpy as np
from scipy import ndimage as nd

from coreio import X, sha
import test_water_turns
from test_water_regions import plane
import water_consensus
import water_guard


def survey(height, votes, masked):
    shown = np.where(masked, np.nan, height)
    p = plane(shown, votes, ~masked)
    p['v'][~votes] = [8, 0, 8, 8, 0, 0, 0, 0]
    return p


class Channels(unittest.TestCase):
    def check(self, height, wet, missing, votes):
        labels, levels = test_water_turns.Turns.pools(wet, height)
        p = survey(height, votes, missing)
        test_water_turns.Turns.transformed(self, p, labels, levels, missing & ~wet & votes)

    def test_missing_return_inside_a_high_bend_cannot_recruit_the_bank(self):
        y, x = np.indices((25, 25))
        floor = ((x >= 12) & (x < 14) & (y < 17)) | ((y >= 15) & (y < 17) & (x >= 12))
        land = nd.binary_dilation(floor, np.ones((3, 3), bool)) & ~floor
        votes = ~land | ((y == 17) & (x == 13))
        for h in (3.5, 4.):
            z = 6.*land+h*floor
            for absent in (16, 18):
                self.check(z, ~land, (y == absent) & (x == 13), votes)

    def test_missing_bank_and_bends_belong_to_different_surfaces(self):
        y, x = np.indices((43, 43))
        cross = (x >= 20) & (x < 22) & (y >= 13) & (y < 31)
        turns = cross | ((x < 22) & (y >= 13) & (y < 15)) | ((x >= 20) & (y >= 29) & (y < 31))
        slope = (y >= x//2+10) & (y < x//2+14)
        arc = (((x >= 13) & (x < 15)) | ((x >= 29) & (x < 31))) & (y < 22)
        arc |= (x >= 13) & (x < 31) & (y >= 20) & (y < 22)
        for floor, col, level, cells, full in (
                (slope, 11, 4., [(12, 7), (22, 11), (29, 11)], True),
                (turns, 24, 4., [(28, 31), (31, 24), (31, 26), (31, 27)], True),
                (arc, 18, 3.5, [(0, 18), (1, 18), (8, 18)], False)):
            self.check_bend(floor, col, level, cells, full)

    def test_channel_floor_and_gaps_at_separate_turns(self):
        y, x = np.indices((43, 43))

        def bends(width):
            top = (y >= 13) & (y < 13+width) & (x < 20+width)
            base = (y >= 29) & (y < 29+width) & (x >= 20)
            link = (x >= 20) & (x < 20+width) & (y >= 13) & (y < 29+width)
            return top | link | base

        arc = (((x >= 13) & (x < 15)) | ((x >= 29) & (x < 31))) & (y < 22)
        arc |= (x >= 13) & (x < 31) & (y >= 20) & (y < 22)
        for floor, col, level, cells, full in (
                (bends(2), 11, 4., [(30, 36)], False),
                (bends(2), 18, 3.5, [(23, 22), (27, 18)], True),
                (bends(2), 18, 3.5, [(13, 9), (14, 6), (14, 10)], True),
                (bends(4), 18, 4., [(17, 18), (18, 18), (18, 19)], True),
                (arc, 11, 4., [(20, 11), (22, 11)], True)):
            self.check_bend(floor, col, level, cells, full)

    def test_interrupted_side_arm_keeps_two_low_pools_beside_an_open_bend(self):
        y, x = np.indices((43, 43))
        left = (x >= 13) & (x < 15) & (y < 22)
        right = (x >= 29) & (x < 31) & (y >= 7) & (y < 22)
        floor = left | right | ((x >= 13) & (x < 31) & (y >= 20) & (y < 22))
        self.check_bend(floor, 18, 4., [(4, 18), (5, 18), (9, 18), (14, 18)], True)
        self.check_bend(floor, 11, 4., [(16, 29), (17, 30)], False)

    def check_bend(self, floor, col, level, cells, full):
        y, x = np.indices(floor.shape)
        rim = nd.binary_dilation(floor, np.ones((3, 3), bool)) & ~floor
        arm = (x == col) & ~floor & ~rim
        z = 6.*rim+level*floor+4.*arm
        wet = ~(rim | arm)
        missing = np.zeros_like(wet)
        missing[tuple(np.array(cells).T)] = True
        with self.subTest(cells=cells):
            self.check(z, wet, missing, wet | ((y == 0) & arm) | full)

    def test_local_dip_on_a_rippled_ridge_is_not_a_parallel_channel(self):
        y, x = np.indices((25, 25))
        pos = 11+np.rint(.9*np.sin(y-12))
        crest = x == pos
        missing = (y == 12) & (np.abs(x-pos) <= 1)
        z = np.where(crest, 4.+.7*(y % 2 == 0), 1.75*(x > pos))
        for votes in (np.ones_like(crest), ~crest | missing):
            self.check(z, ~crest, missing, votes)

    def test_bends_on_one_bank_do_not_form_a_second_channel(self):
        y, x = np.indices((33, 37))
        rng = np.random.default_rng(125)
        offset = np.cumsum(rng.integers(-1, 2, size=len(y)))
        edge = 16+np.clip(offset, -6, 6)[y]
        crest = x == edge
        missing = ((np.abs(y-16) <= 1) & (np.abs(x-edge) == 1)) | (crest & (y == 16))
        for ridge in (4.+.8*(np.abs(y-16) == 1), 4.+.8*(y % 2)):
            z = np.where(crest, ridge, 1.75*(x > edge))
            self.check(z, ~crest, missing, np.ones_like(crest))

    def test_a_cross_dam_in_a_channel_may_have_its_own_gap(self):
        y, x = np.indices((55, 37))
        for width, depth, slope in ((1, 1, 0), (2, 2, 0), (3, 1, 1), (4, 3, 1), (8, 2, 1)):
            lo = 18-width//2
            floor = (x >= lo) & (x < lo+width)
            bank = (x == lo-1) | (x == lo+width)
            line = 24+slope*(x-lo)
            top = floor & (y >= line) & (y < line+depth)
            gap = top & (x == 18)
            for level, state in ((0., 'measured'), (0., 'absent'), (1.75, 'absent'),
                                 (0., 'open'), (0., 'end')):
                dam = top & ~(gap & (state == 'open'))
                missing = (gap & (state == 'absent')) | (top & (x == lo+width-1) & (state == 'end'))
                z = (3.5+level*(y >= line+depth))*floor
                z[bank] = 7.
                z[dam] = 6.
                with self.subTest(width=width, depth=depth, level=level, state=state):
                    self.check(z, ~(bank | dam), missing, np.ones_like(floor))

    def test_screen_and_projection_record_the_same_channel_solver(self):
        import test_water_lineage
        from coreio import load, save
        sample = test_water_lineage.SharedSurvey()
        self.addCleanup(sample.doCleanups)
        sample.setUp()
        name = 'scene_pipeline/water_channels.py'
        digest = sha(X/name)
        self.assertEqual(water_consensus.drivers().get(name), digest)
        file = sample.middle/'variant.json'
        record = load(file)
        self.assertEqual(record.get('channels'), digest)
        save(file, dict(record, channels='obsolete'))
        with self.assertRaises(ValueError):
            water_guard._screened_map(sample.final/'map')


class CrossSections(unittest.TestCase):
    def test_unaligned_shoulder_may_not_borrow_a_higher_crest(self):
        from scene_pipeline.water_paths import _clear_flanks
        y, x = np.indices((15, 29))
        crest = (x == 10) & (y == 5)
        shoulder = ((x == 12) | (x == 21)) & (y == 8)
        for h in (3., 4., 5.):
            z = 4.*crest+h*shoulder
            expected = (abs(x-10) <= 2) & (y == 5)
            expected |= ((abs(x-21) <= 2) | ((h >= 4.) & (abs(x-12) <= 2))) & (y == 8)
            np.testing.assert_array_equal(_clear_flanks(crest, shoulder, z), ~expected)

    def test_a_single_step_between_measured_ends_can_only_use_missing_cells(self):
        from scene_pipeline.water_crests import _hole
        y, x = np.indices((13, 19))
        edge = 7+(y > 6)
        ridge = (x == edge) & (y != 6)
        for col in (7, 8):
            gap = (y == 6) & (x == col)
            np.testing.assert_array_equal(_hole(ridge, ~gap, gap & False), gap)
            self.assertFalse(_hole(ridge, ~gap, gap).any())

    def test_rim_needs_a_candidate_and_cannot_seal_a_supported_floor(self):
        from scene_pipeline.water_crests import _basin_rim
        y, x = np.indices((15, 17))
        level = (x >= 6) & (x <= 10) & (y >= 3) & (y <= 11)
        bridge = (y == 7) & (x == 8)
        valley = level & ~bridge
        rim = (x == 5) & (y >= 3) & (y <= 11)
        wet = (y != 7) | level
        z = 2.*level+rim*(2.+(y >= 6))
        for upper in (True, False):
            support = valley & (upper | (y != 6))
            actual = _basin_rim(bridge.copy(), valley, support, wet, rim, z, bridge, bridge.T & False)
            expected = (rim & wet & (z == 3.)) | (bridge & ~np.bool_(upper))
            np.testing.assert_array_equal(actual, expected)

    def test_crossing_witness_must_reach_two_of_the_actual_floor_components(self):
        from scene_pipeline.water_channels import _wall_between
        y, x = np.indices((9, 13))
        gap = (x == 6) & (y == 3)
        z = (x == 6)*5.
        for ids in ((1, 3, 2), (3, 2, 1), (1, 2, 3)):
            bank = np.zeros_like(x)
            bank[3, 5], bank[3, 7], bank[2, 6] = ids
            for end, seen in ((ids[1], True), (ids[2], True), (ids[0], False), (4, False)):
                bank[4, 5], bank[4, 7] = ids[0], end
                actual = _wall_between(gap, gap.astype(int), bank, z, ~gap)
                np.testing.assert_array_equal(actual, gap & seen)

    def test_a_hidden_cell_or_low_wall_breaks_a_profile(self):
        from scene_pipeline.water_channels import _first_floor
        z = np.zeros((4, 12))
        bank = np.zeros_like(z, dtype=int)
        bank[:, 8] = 3
        bank[3, 6] = 4
        z[:, 2] = [3., 3., .25, 2.]
        valid = np.ones_like(bank, bool)
        valid[1, 5] = False
        got = _first_floor(np.arange(4), np.full(4, 2), 0, 1, bank, z, valid)
        np.testing.assert_array_equal(got, [3, 0, 0, 4])
