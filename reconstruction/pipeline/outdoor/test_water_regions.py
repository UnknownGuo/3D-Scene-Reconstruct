"""The grid, its independent screen and the downstream loader must agree."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from scipy import ndimage as nd

from coreio import load
from observation import arrays
from scene_pipeline.water_ledger import check_body_ledger
from votes import water
from water_guard import screen


def plane(z, vote=None, good=None):
    z = np.asarray(z, dtype='f')
    v = np.tile(np.array([8, 0, 8, 8, 8, 0, 8, 8], dtype='u2'), (*z.shape, 1))
    if vote is not None:
        v[~vote] = 0
    return dict(z=z, good=np.ones(z.shape, bool) if good is None else good, v=v,
                grade=np.zeros_like(z), e=np.ones(z.shape, bool))


def initial(p):
    before = {k: a.copy() for k, a in p.items()}
    with TemporaryDirectory() as tmp:
        q = SimpleNamespace(shape=p['z'].shape, out=Path(tmp))
        water(q, p)
        c = arrays(q.out / 'water.npz')
        r = load(q.out / 'water.json')
    for k in p:
        np.testing.assert_array_equal(p[k], before[k])
    return c, r


class Regions(unittest.TestCase):
    def check(self, c, r, expected, wet):
        np.testing.assert_array_equal(c['w'] > 0, wet)
        np.testing.assert_array_equal(c['body'] > 0, wet)
        self.assertTrue(np.isnan(c['level'][~wet]).all())
        self.assertEqual(r['cells'], int(wet.sum()))
        self.assertEqual(len(r['bodies']), len(expected))
        for row in r['bodies']:
            use = c['body'] == row['id']
            self.assertEqual(row['cells'], int(use.sum()))
            self.assertEqual(nd.label(use)[1], 1)
            self.assertEqual(row['cells'], row['sam2'])
            self.assertEqual(row['cells'], row['ade2'])
        for mask, height in expected:
            self.assertEqual(len(np.unique(c['body'][mask])), 1)
            np.testing.assert_array_equal(c['level'][mask], np.float32(height))

    def test_rotated_barriers_and_separate_levels(self):
        for width in (1, 3, 6):
            for k in range(4):
                for right_level in (.3, 0., 1.75):
                    with self.subTest(width=width, rotation=k, downstream=right_level):
                        x = np.rot90(np.indices((10, 24 + width))[1], k)
                        left, right = x < 12, x >= 12 + width
                        z = np.where(left, 0., np.where(right, right_level, 4.))
                        p = plane(z)
                        c, r = initial(p)
                        for a, b in ((c, r), screen(c, r, p)):
                            self.check(a, b, [(left, 0.), (right, right_level)], left | right)
                            self.assertNotEqual(a['body'][left][0], a['body'][right][0])

    def test_diagonal_is_not_an_open_channel(self):
        y, x = np.indices((14, 14))
        a = (x < 7) & (y < 7)
        b = (x >= 7) & (y >= 7)
        c, r = initial(plane(np.where(a, 0., .3), a | b))
        self.check(c, r, [(a, 0.), (b, .3)], a | b)

    def test_single_cell_opening_retains_one_pool(self):
        y, x = np.indices((11, 25))
        dam = (x == 12) & (y != 5)
        c, r = initial(plane(np.where(dam, 5., .2)))
        self.check(c, r, [(~dam, .2)], ~dam)

    def test_split_off_small_pool_is_accounted_for(self):
        x = np.indices((5, 20))[1]
        c, r = initial(plane(np.where(x == 15, 4., .8)))
        self.check(c, r, [(x < 15, .8)], x < 15)
        self.assertEqual(sum(v['cells'] for v in r['rejected']), 25)
        self.assertEqual(r['cells'] + sum(v['cells'] for v in r['rejected']), x.size)

    def test_one_side_cannot_supply_missing_height_across_barrier(self):
        x = np.indices((10, 26))[1]
        z = np.where(x < 12, 0., np.where(x < 14, 4., np.nan))
        c, r = initial(plane(z, good=x < 14))
        self.check(c, r, [(x < 12, 0.)], x < 12)
        self.assertEqual(sum(v['cells'] for v in r['rejected']), 140)

    def test_flat_high_water_not_a_dam(self):
        p = plane(np.full((10, 32), 12.))
        c, r = initial(p)
        self.check(c, r, [(p['good'], 12.)], p['good'])

    def test_invalid_wet_codes_and_residual_height(self):
        for code, level in ((-1, np.nan), (3, .25), (0, 0.), (0, np.inf), (False, np.nan)):
            wet = code > 0
            c = dict(w=np.array([[code]]), level=np.array([[level]]),
                     body=np.array([[int(wet)]]))
            rows = [dict(id=1, cells=1, source='inferred', level=.25)] if wet else []
            with self.subTest(code=code, level=level), self.assertRaises(ValueError):
                check_body_ledger(c, rows, int(wet), 'test')

    def test_body_cannot_mix_codes_or_stable_provenance(self):
        c = dict(w=np.array([[2, 4]]), level=np.full((1, 2), .5), body=np.ones((1, 2), int))
        row = dict(id=1, cells=2, source='inferred', level=.5)
        for codes, source in (([2, 4], 'inferred'), ([4, 4], 'inferred'), ([2, 2], 'temporary')):
            c['w'][0] = codes
            with self.subTest(codes=codes, source=source), self.assertRaises(ValueError):
                check_body_ledger(c, [dict(row, source=source)], 2, 'parent')

    def test_forged_stable_sectors_are_not_reused(self):
        p = plane(np.zeros((12, 10)))
        c, r = initial(p)
        c['w'][:] = 2
        r['bodies'][0].update(source='inferred', sectors=[3., 3., 3.])
        with self.assertRaises(ValueError):
            screen(c, r, p)

    def test_in_range_ripple_cannot_create_a_dry_island(self):
        z = np.zeros((21, 32))
        z[10, 14:17] = [-.3, .3, -.3]
        for k in range(4):
            with self.subTest(k=k):
                p = plane(np.rot90(z, k))
                c, r = initial(p)
                self.check(c, r, [(p['good'], 0.)], p['good'])

    def test_high_exposed_islet_is_still_dry(self):
        y, x = np.indices((21, 32))
        dry = ((y-10)**2 + (x-14)**2) <= 9
        c, r = initial(plane(dry * 3.))
        self.check(c, r, [(~dry, 0.)], ~dry)

    def test_local_ripple_cannot_drop_a_small_connected_margin(self):
        y, x = np.indices((14, 26))
        wet = (x < 20) | ((y == 6) & (x < 23))
        z = np.zeros(x.shape)
        z[6, 19:22] = [-.3, .3, -.3]
        p = plane(z, wet, wet)
        c, r = initial(p)
        self.check(c, r, [(wet, 0.)], wet)

    def test_uneven_sides_retain_both_supported_heights(self):
        y, x = np.indices((11, 29))
        a, b = x < 13, x >= 16
        c, r = initial(plane(np.where(a, 0., np.where(b, .4, 4.))))
        self.check(c, r, [(a, 0.), (b, .4)], a | b)
