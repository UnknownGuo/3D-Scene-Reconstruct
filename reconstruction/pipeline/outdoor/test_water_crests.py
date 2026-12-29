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
