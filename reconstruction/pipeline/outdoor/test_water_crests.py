"""Analytic vote grids, including ridges crossing the array corners."""
import unittest

import numpy as np

from scene_pipeline.water_pools import footprint
from test_water_regions import initial, plane
from water_guard import screen
from water_review import check_screen


class Crests(unittest.TestCase):
    def check_grids(self, p, expected, levels, unknown):
        raw, log = initial(p)
        guarded, record = screen(raw, log, p)
        for water, info in ((raw, log), (guarded, record)):
            np.testing.assert_array_equal(water['w'] > 0, expected > 0)
            np.testing.assert_array_equal(water['un'], unknown)
            self.assertTrue(np.all(water['barrier'][unknown]))
            self.assertEqual(info['cells'], int((expected > 0).sum()))
            self.assertEqual(len(info['bodies']), len(levels))
            ids = set()
            for label, h in enumerate(levels, start=1):
                cells = expected == label
                key = water['body'][cells][0]
                np.testing.assert_array_equal(water['body'] == key, cells)
                np.testing.assert_array_equal(water['level'][cells], np.float32(h))
                ids.add(key)
            self.assertEqual(len(ids), len(levels))
        check_screen(guarded, record, p)
        groups, _, refs = footprint(p, guarded)
        np.testing.assert_array_equal(groups > 0, expected > 0)
        self.assertEqual(len(refs), len(levels))

    def test_diagonal_gap_and_measured_endpoint(self):
        for mirror in (1, -1):
            for k in range(4):
                y, x = np.rot90(np.indices((25, 25))[:, :, ::mirror], k, axes=(1, 2))
                for row, h, missing in ((12, .3, True), (0, 1.75, False), (12, 0., True)):
                    with self.subTest(rotation=k, mirror=mirror, row=row, high=h):
                        dam = x == y
                        hit = dam & (y == row)
                        z = np.where(dam, 4., np.where(x > y, h, 0.))
                        z[hit & missing] = 0.
                        p = plane(z, ~dam | hit, ~(hit & missing))
                        p['v'][dam & ~hit] = [8, 0, 8, 8, 0, 0, 0, 0]
                        self.check_grids(p, (x < y) + 2*(x > y), [0., h], hit & missing)

    def test_oblique_clips_and_missing_flanks(self):
        y, x = np.indices((25, 25))
        for slope in (.25, .5, .75, 1.):
            for width in (1, 3):
                left = np.floor((y-12)*slope+12)
                a, b = x < left, x >= left + width
                crest = ~(a | b)
                for gap in (crest & (abs(y-12) <= 1), crest & (y == 0),
                            ((x == left-1) | (x == left+width)) & (y == 24)):
                    with self.subTest(slope=slope, width=width, at=np.argwhere(gap)[0]):
                        z = np.where(crest, 4., np.where(a, 0., 1.75))
                        z[gap] = np.nan
                        self.check_grids(plane(z, good=~gap), a+2*b, [0., 1.75], gap & crest)

    def test_opening_and_unknown_pass_are_different(self):
        y, x = np.indices((25, 25))
        for opening in ((y == 12), (abs(y-12) <= 3), y <= 2):
            dam = (x == y) & ~opening
            gap = dam & (y == 18)
            p = plane(np.where(dam & ~gap, 4., 0.), good=~gap)
            self.check_grids(p, (~dam).astype(int), [0.], gap)

    def test_projection_only_gap_cannot_reopen_a_crest(self):
        y, x = np.indices((25, 25))
        gap = (x == y) & (y == 12)
        p = plane(np.where(x == y, 4., 0.), x < y, ~gap)
        p['v'][gap | (x > y)] = [12, 0, 12, 12, 8, 2, 8, 8]
        guarded, report = screen(*initial(p), p)
        check_screen(guarded, report, p)
        for protections in (None, np.zeros_like(x, bool)):
            groups, _, _ = footprint(p, guarded, protected=protections)
            np.testing.assert_array_equal(groups > 0, x < y)
        # A measured low opening is an eligible route in the same domain.
        p['good'][gap] = True
        p['z'][gap] = 0.
        guarded, report = screen(*initial(p), p)
        groups, _, _ = footprint(p, guarded)
        np.testing.assert_array_equal(groups > 0, (x != y) | gap)

    @staticmethod
    def profiles():
        y, x = np.indices((25, 25))
        for start, width, missing in (
                (6+y//2, 2, ((y == 11) | (y == 12)) & (x == 12)),
                (13+y//2, 1, (y == 21) & (x == 23)),
                (9+y//4, 2, (y == 12) & (x == 12)),
                (y, 2, (y == 21) & ((x == 21) | (x == 22)))):
            yield x < start, x >= start+width, missing

    def test_partial_profiles_and_lateral_exits(self):
        for left, right, missing in self.profiles():
            for k in range(4):
                for mirror in (1, -1):
                    a, b, gap = (np.rot90(t[:, ::mirror], k) for t in (left, right, missing))
                    for h, voted in ((.3, a | b | gap), (1.75, None)):
                        with self.subTest(k=k, flip=mirror, h=h, cells=int(left.sum())):
                            z = np.where(a, 0., np.where(b, h, 4.))
                            z[gap] = np.nan
                            self.check_grids(plane(z, voted, ~gap), a+2*b, [0., h], gap)

    def test_projection_write_and_ledger_at_clipped_pass(self):
        import water_review as review
        from test_water_pools import project
        for left, right, bridge in list(self.profiles())[:2]:
            for state in ('high', 'unknown', 'low'):
                with self.subTest(left=int(left.sum()), state=state):
                    z = np.where(left | right, 0., 4.)
                    z[bridge] = {'high': 4., 'unknown': np.nan, 'low': 0.}[state]
                    p = plane(z, left, np.isfinite(z))
                    p['v'][right | bridge] = [12, 0, 12, 12, 8, 2, 8, 8]
                    prior, log = screen(*initial(p), p)
                    check_screen(prior, log, p)
                    land = np.where(left, np.nan, 0.).astype('f')
                    mesh = dict(w=prior['w'], level=prior['level'], ambig=prior['un'],
                                src=(~left).astype('u1'), h=land, a=land, cls=left*6)
                    no = np.zeros_like(left)
                    votes = np.zeros(left.shape+(7,), 'f')
                    grid = dict(num=12+no, agree=12+no, vote=votes)
                    parts = mesh, prior, p, grid, no, no
                    raw, refs = project(parts)
                    addition = (bridge | right) if state == 'low' else no
                    np.testing.assert_array_equal(raw['groups'] > 0, left | addition)
                    delta, items = review.classify(*parts, raw, refs)
                    np.testing.assert_array_equal(delta['add'], addition)
                    materials = dict(direct=no, reason=no.astype('u1'))
                    _, child, _ = review.update(mesh, prior, materials, p, grid,
                                               dict(scores=votes), delta)
                    rows = review.body_records(prior, log, child, delta, items, raw['groups'])
                    np.testing.assert_array_equal(child['body'], (left | addition).astype('i'))
                    np.testing.assert_array_equal(child['level'][left | addition], 0.)
                    self.assertEqual(rows[0]['cells'], int(left.sum()+addition.sum()))
                    np.testing.assert_array_equal(child['un'], bridge & (state == 'unknown'))

    def test_missing_samples_have_no_height_datum(self):
        y, x = np.indices((25, 25))
        a, b = x < 12, x > 13
        gap = (x == 12) & (y == 0)
        valid = ~(gap | ((x == 10) & (y > 0) & (y < 4)))
        for delta in (0., -10., 10.):
            with self.subTest(delta=delta):
                z = np.where(a, 0., np.where(b, .3, 4.)) + delta
                z[~valid] = np.nan
                self.check_grids(plane(z, good=valid), a+2*b, [delta, .3+delta], gap)

    def test_empty_and_malformed_projection_heights(self):
        z = np.zeros((10, 10))
        p = plane(z, z > 0)
        guarded, report = screen(*initial(p), p)
        self.assertEqual((report['cells'], report['bodies']), (0, []))
        self.assertFalse(footprint(p, guarded)[0].any())
        p = plane(z, z == 0)
        guarded, _ = screen(*initial(p), p)
        for bad in (dict(z=z[:, :1]), dict(good=z[:, :1] > 0),
                    dict(z=z.astype(int)), dict(good=z)):
            with self.subTest(changed=list(bad)), self.assertRaises(ValueError):
                footprint(dict(p, **bad), guarded)

    def test_straight_strip_needs_a_coherent_height_and_width(self):
        from scene_pipeline.water_crests import _strip_ends
        y, x = np.indices((16, 20))
        peaks = (x == 8) & (y < 10)
        valid = (x != 8) | (y < 10)
        z = np.where(peaks, 4., 0.)
        gap, _ = _strip_ends(peaks, valid, z)
        # Only unilateral withholding is justified past the measured end.
        np.testing.assert_array_equal(gap, (x == 8) & (y >= 10) & (y < 13))
        for moved in (np.where(peaks & (y < 3), 5., z),
                      np.where((x == 9) & (y == 10), 4., z)):
            self.assertFalse(_strip_ends(peaks, valid, moved)[0].any())

    def test_clipped_straight_profiles_and_moving_shoulders(self):
        y, x = np.indices((25, 25))
        for start, width, gap_row in ((16+y//4, 5, 18), (13+y//2, 1, 23), (y, 2, 1)):
            a, b = x < start, x >= start+width
            dam = ~(a | b)
            for missing in (dam, (x == start-1) | (x == start+width)):
                gap = missing & (y == gap_row)
                with self.subTest(width=width, row=gap_row, missing=int(gap.sum())):
                    z = np.where(a, -10., np.where(b, -9.7, -6.))
                    z[gap] = np.nan
                    self.check_grids(plane(z, good=~gap), a+2*b, [-10., -9.7], gap & dam)
