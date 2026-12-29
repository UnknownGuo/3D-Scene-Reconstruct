"""Dry crests, uncertain crossings and real channels on the original vote grid."""
import unittest

import numpy as np

from test_water_regions import plane, initial
from water_guard import screen


class Partition(unittest.TestCase):
    def run_pair(self, p, truth, heights):
        data, info = initial(p)
        for grid, report in ((data, info), screen(data, info, p)):
            np.testing.assert_array_equal(grid['w'] > 0, truth > 0)
            self.assertEqual(len(report['bodies']), len(heights))
            ids = []
            for label, h in enumerate(heights, 1):
                region = truth == label
                ids.append(grid['body'][region][0])
                np.testing.assert_array_equal(grid['body'][region], ids[-1])
                np.testing.assert_array_equal(grid['level'][region], np.float32(h))
                self.assertEqual(next(r['cells'] for r in report['bodies']
                                      if r['id'] == ids[-1]), int(region.sum()))
            self.assertEqual(len(set(ids)), len(ids))
            self.assertEqual(report['cells'] + sum(r['cells'] for r in report['rejected']),
                             int((p['v'][:, :, 4] > 0).sum()))
        return data, info

    def test_dry_votes_and_single_false_positive(self):
        for w in (1, 3):
            y, x = np.indices((10, 24+w))
            a, b = x < 12, x >= 12+w
            for extra in (False, True):
                for right in (0., .3, 1.75):
                    for k in range(4):
                        with self.subTest(width=w, extra=extra, right=right, rotation=k):
                            z = np.where(a, 0., np.where(b, right, 4.))
                            vote = a | b | ((y == 5) & (x == 12) & extra)
                            self.run_pair(plane(np.rot90(z, k), np.rot90(vote, k)),
                                          np.rot90(a + 2*b, k), [0., right])

    def test_unmeasured_gap_is_not_a_measured_opening(self):
        y, x = np.indices((11, 25))
        a, b = x < 12, x > 12
        gap = (y == 5) & (x == 12)
        for all_votes in (False, True):
            for high in (.3, 1.75):
                for k in range(4):
                    with self.subTest(full=all_votes, high=high, k=k):
                        z = np.where(a, 0., np.where(b, high, 4.))
                        # A finite numeric fill with no valid observation is not a waterline.
                        z[gap] = 0.
                        vote = a | b | gap | all_votes
                        p = plane(np.rot90(z, k), np.rot90(vote, k), np.rot90(~gap, k))
                        c, _ = self.run_pair(p, np.rot90(a + 2*b, k), [0., high])
                        np.testing.assert_array_equal(c['un'], np.rot90(gap, k))

    def test_measured_opening_and_route_around_the_end(self):
        for w in (1, 3):
            y, x = np.indices((11, 24+w))
            for row in (0, 5, 10):
                wet = (x < 12) | (x >= 12+w) | (y == row)
                for vote in (None, wet):
                    with self.subTest(width=w, row=row, complete=vote is None):
                        self.run_pair(plane(np.where(wet, .2, 5.), vote), wet, [.2])

    def test_one_side_keeps_its_full_record(self):
        y, x = np.indices((12, 25))
        a, b = x < 12, x > 12
        for upper in (True, False):
            original = None
            for h in (0., -.3, .3, 1.75):
                z = np.where(a, 0., np.where(b, h, 4.))
                p = plane(z, a | b | (y == 5) if upper else None)
                p['v'][b, 2:] = [6, 6, 6, 0, 6, 6]
                c, r = self.run_pair(p, a + 2*b, [0., h])
                row = next(e for e in r['bodies'] if e['id'] == c['body'][0, 0])
                if original is None:
                    original = row
                self.assertEqual(row, original)

    def test_island_with_dry_votes(self):
        y, x = np.indices((7, 7))
        wet = (abs(y-3) > 1) | (abs(x-3) > 1)
        self.run_pair(plane(np.where(wet, 0., 4.), wet), wet, [0.])

    def test_area_floor_is_not_a_connectivity_rule(self):
        from scene_pipeline.water_regions import components
        for n in (1, 3):
            y, x = np.indices((2, 2) if n == 1 else (3, 7))
            for opened in (False, True):
                wet = ((y == x) | ((x == 1) & (y == 0) & opened) if n == 1 else
                       (x != n) | ((y == 1) & opened))
                parts = [int(m.sum()) for _, m in components(wet)]
                self.assertEqual(parts, [2*n*n+1] if opened else [n*n, n*n])
                self.run_pair(plane(np.zeros_like(x), wet), np.zeros_like(x), [])

    def test_disputed_child_has_no_access_to_sibling_votes(self):
        x = np.indices((10, 25))[1]
        a, b = x < 12, x > 12
        p = plane(np.where(a, 0., np.where(b, .3, 4.)))
        p['v'][a, 7] = 0
        c, r = initial(p)
        result, h = screen(c, r, p)
        self.assertEqual([r['cells'], h['before'], h['cells'], h['disputed_cells']],
                         [240, 240, 120, 120])
        np.testing.assert_array_equal(result['disputed'], a)
        np.testing.assert_array_equal(result['w'] > 0, b)
        np.testing.assert_array_equal(result['level'][b], np.float32(.3))
        self.assertEqual(h['rejected'][-1]['coincident'], 0)

    def test_malformed_evidence_rejected_before_write(self):
        for change in (dict(good=np.ones((8, 8), int)), dict(z=np.ones((8, 1))),
                       dict(v=np.zeros((8, 8, 8), float)), dict(v=np.zeros((8, 8, 7), 'u2'))):
            with self.subTest(field=list(change)), self.assertRaises(ValueError):
                initial(dict(plane(np.zeros((8, 8))), **change))

    def test_unmeasured_side_cannot_take_its_level_from_dry_land(self):
        for width in (1, 3):
            y, x = np.indices((10, 24+width))
            a, b = x < 12, x >= 12+width
            z = np.where(a, 0., np.where(b, np.nan, 4.))
            for vote in (a | b, a | b | (y == 5)):
                with self.subTest(width=width, votes=int(vote.sum())):
                    c, _ = self.run_pair(plane(z, vote, ~b), a, [0.])
                    np.testing.assert_array_equal(c['un'], b)

    def test_missing_single_bank_sample_cannot_reconnect_dam(self):
        for width in (1, 3):
            x = np.indices((10, 24+width))[1]
            a, b = x < 12, x >= 12+width
            for col in (11, 12+width):
                with self.subTest(col=col, width=width):
                    z = np.where(a, 0., np.where(b, 1.75, 4.))
                    z[5, col] = np.nan
                    self.run_pair(plane(z, good=np.isfinite(z)), a + 2*b, [0., 1.75])

    def test_ripple_in_real_channel_keeps_its_connection(self):
        y, x = np.indices((11, 25))
        wet = (x != 12) | (y == 5)
        z = np.where(wet, 0., 4.)
        z[5, 11:14] = [-.3, .3, -.3]
        for vote in (None, wet):
            with self.subTest(all_votes=vote is None):
                self.run_pair(plane(z, vote), wet, [0.])

    def test_missing_patch_in_crest_stays_unresolved(self):
        x = np.indices((11, 25))[1]
        a, b = x < 12, x > 12
        for height in (.3, 1.75):
            for count in (1, 2, 3):
                with self.subTest(height=height, count=count):
                    z = np.where(a, 0., np.where(b, height, 4.))
                    z[4, 11] = np.nan
                    z[5:5+count, 12] = np.nan
                    c, _ = self.run_pair(plane(z, good=np.isfinite(z)), a + 2*b, [0., height])
                    np.testing.assert_array_equal(c['un'], ~np.isfinite(z) & (x == 12))

    def test_low_point_not_a_high_crest_between_local_troughs(self):
        y, x = np.indices((11, 25))
        wet = (x != 12) | (y == 5)
        z = np.where(wet, 0., 4.)
        z[5, 11:14] = [-.5, 0., -.5]
        self.run_pair(plane(z), wet, [0.])

    def test_dry_rim_cannot_replace_last_measured_water_points(self):
        x = np.indices((12, 25))[1]
        a, b = x < 12, x > 12
        valid = (x <= 12) | (x == 24)
        valid[-1, -1] = False
        z = np.where(a, 0., np.where(b, .3, 4.))
        c, _ = initial(plane(z, a | b, valid))
        self.assertTrue((c['w'][a] > 0).all())
        self.assertFalse((c['w'][b] > 0).any())
        self.assertTrue(c['un'][~valid].all())

    def test_nonfinite_sample_is_not_used_in_guard_fit(self):
        z = np.zeros((8, 8))
        z[4, 5] = np.nan
        p = plane(z)
        c, r = initial(p)
        _, info = screen(c, r, p)
        self.assertEqual(info['bodies'][0]['points'], 63)
        self.assertTrue(np.isfinite(info['bodies'][0]['tilt']))

    def test_small_split_and_invalid_level_are_logged(self):
        x = np.indices((6, 10))[1]
        for z in (np.where(x == 4, 4., .2), np.full(x.shape, 1.e40)):
            p = dict(plane(np.zeros_like(z)), z=z)
            c, r = initial(p)
            self.assertEqual(sum(a['cells'] for a in r['rejected']) + r['cells'], x.size)
            if z[0, 0] > 1.e30:
                self.assertEqual(r['cells'], 0)
                self.assertEqual(r['rejected'][0]['reason'], 'non-finite level')
            else:
                self.assertEqual(sorted(row['cells'] for row in r['bodies']), [24, 30])
                self.assertEqual(c['barrier'].sum(), 6)

    def test_all_remnants_too_small_are_accounted_for(self):
        for size in (6, 9):
            x = np.indices((4, size))[1]
            p = plane(np.where(x == 3, 4., 0.))
            c, r = self.run_pair(p, np.zeros_like(x), [])
            self.assertEqual(int(c['barrier'].sum()), 4)
            self.assertEqual(r['rejected'], [
                dict(cells=4, reason='inconsistent level'),
                dict(cells=x.size-4, reason='small component')])

    def test_tile_input_order_and_island_perimeter(self):
        x = np.indices((10, 25))[1]
        a, b = x < 12, x > 12
        ref = plane(np.where(a, 0., np.where(b, .3, 4.)))
        for split in (6, 12, 13):
            for order in ((0, 1), (1, 0)):
                tiles = (slice(None, split), slice(split, None))
                p = {key: np.empty_like(v) for key, v in ref.items()}
                for i in order:
                    for key in p:
                        p[key][:, tiles[i]] = ref[key][:, tiles[i]]
                self.run_pair(p, a + 2*b, [0., .3])
        y, x = np.indices((7, 7))
        dry = (abs(y-3) <= 1) & (abs(x-3) <= 1)
        c, _ = self.run_pair(plane(np.where(dry, 4., 0.)), ~dry, [0.])
        wet = c['w'] > 0
        def perimeter(a):
            return sum(int(np.count_nonzero(np.diff(a, axis=i))) for i in (0, 1))
        # Unit-cell edge counts on the test matrix, independent of product scale.
        self.assertEqual(perimeter(wet), 12)
        self.assertEqual(perimeter(np.pad(wet, 1)) - perimeter(wet), 28)

    def test_input_shape_or_broken_partition_fails_before_persist(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        from votes import water
        p = plane(np.zeros((8, 8)))
        with TemporaryDirectory() as folder:
            q = SimpleNamespace(out=Path(folder), shape=(8, 7))
            with self.assertRaisesRegex(ValueError, 'water grid shape'):
                water(q, p)
            q.shape = (8, 8)
            with patch('scene_pipeline.water_regions.components', return_value=()):
                with self.assertRaisesRegex(ValueError, 'water candidate accounting'):
                    water(q, p)
            self.assertEqual(list(q.out.iterdir()), [])

    def test_dam_end_and_adjacent_dropouts(self):
        for width in (1, 3):
            y, x = np.indices((10, 24+width))
            a, b = x < 12, x >= 12+width
            for col in (11, 12, 12+width):
                for h in (.3, 1.75):
                    for k in range(4):
                        with self.subTest(width=width, col=col, h=h, rotation=k):
                            z = np.where(a, 0., np.where(b, h, 4.))
                            z[0, col] = np.nan
                            p = plane(np.rot90(z, k), good=np.rot90(np.isfinite(z), k))
                            c, _ = self.run_pair(p, np.rot90(a + 2*b, k), [0., h])
                            self.assertEqual(int(c['un'].sum()), int(col == 12))

    def test_long_measured_opening_with_low_entrances(self):
        for width in (3, 4, 6):
            y, x = np.indices((11, 24+width))
            for row in (0, 5, 10):
                wet = (x < 12) | (x >= 12+width) | (y == row)
                z = np.where(wet, 0., 4.)
                z[row, 11] = z[row, 12+width] = -.5
                for vote in (None, wet):
                    for k in range(4):
                        with self.subTest(width=width, row=row, all_votes=vote is None, rotation=k):
                            p = plane(np.rot90(z, k), None if vote is None else np.rot90(vote, k))
                            self.run_pair(p, np.rot90(wet, k), [0.])

    def test_low_dry_bank_cannot_overrule_sparse_interior(self):
        y, x = np.indices((11, 25))
        a, b = x < 12, x > 12
        for h in (.48, .8, 1., 1.1, 1.2):
            for count in (1, 11, 12):
                valid = ~b | ((y == 5) & (x <= 12+count))
                z = np.where(a | b, 0., h)
                for k in range(4):
                    with self.subTest(h=h, count=count, rotation=k):
                        p = plane(*(np.rot90(t, k) for t in (z, a | b, valid)))
                        claim = a + 2*b if count == 12 else a
                        levels = [0., 0.] if count == 12 else [0.]
                        c, _ = self.run_pair(p, np.rot90(claim, k), levels)
                        np.testing.assert_array_equal(c['un'], np.rot90(~valid & (claim == 0), k))

    def test_sparse_interior_with_consistent_shore_remains_supported(self):
        y, x = np.indices((11, 25))
        a, b = x < 12, x > 12
        valid = ~b | ((y == 5) & (x < 24))
        p = plane(np.where(a, 1.75, 0.), a | b, valid)
        self.run_pair(p, a + 2*b, [1.75, 0.])
