"""The initial water screen must validate votes.water's JSON and grid together."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from coreio import load
from observation import arrays
from votes import water
from water_guard import screen


class GuardWater(unittest.TestCase):
    def setUp(self):
        shape = (5, 6)
        self.codes = dict(w=np.full(shape, 4, 'u1'), body=np.ones(shape, 'i4'),
                          level=np.full(shape, .4, 'f4'), un=np.zeros(shape, bool))
        self.entry = dict(id=1, cells=30, level=.4, source='temporary', sectors=[.5, .4, .6])
        self.info = dict(bodies=[self.entry], rejected=[], cells=30)
        self.plane = dict(good=np.ones(shape, bool), v=np.zeros(shape + (8,), 'u2'),
                          z=np.full(shape, .4))

    def test_votes_to_screen_roundtrip(self):
        with TemporaryDirectory() as directory:
            q = SimpleNamespace(shape=(30, 36), out=Path(directory))
            plane = dict(z=np.full(q.shape, .4, 'f4'), good=np.ones(q.shape, bool),
                         v=np.zeros(q.shape + (8,), 'u2'), grade=np.zeros(q.shape, 'f4'))
            plane['v'][6:24, 6:30, [2, 4, 6, 7]] = 3
            water(q, plane)
            codes = arrays(q.out / 'water.npz')
            out, log = screen(codes, load(q.out / 'water.json'), plane)
            self.assertEqual(log['cells'], 18 * 24)
            self.assertEqual(log['bodies'][0]['source'], 'inferred')
            self.assertTrue(log['bodies'][0]['consistent_shore'])
            np.testing.assert_array_equal(out['level'], codes['level'])

    def test_source_mismatch_and_corrupt_sectors_fail_closed(self):
        for change in (dict(source='inferred'), dict(sectors=[.4, .4, float('nan')])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                screen(self.codes, dict(self.info, bodies=[dict(self.entry, **change)]), self.plane)

    def test_consistent_far_shore_alone_is_not_support(self):
        self.entry['sectors'] = [4.5, 4.4, 4.6]
        out, log = screen(self.codes, self.info, self.plane)
        self.assertEqual((log['cells'], log['disputed_cells'], log['before']), (0, 30, 30))
        self.assertEqual(log['bodies'], [])
        self.assertFalse(log['rejected'][0]['consistent_shore'])
        self.assertTrue(out['disputed'].all())
        self.assertFalse(out['body'].any() or out['w'].any())
        self.assertTrue(np.isnan(out['level']).all())
        self.assertTrue((self.codes['w'] == 4).all())

    def test_every_sector_must_obey_the_producer_contact_bound(self):
        for edge in (.92, -.12):
            with self.subTest(edge=edge):
                self.entry['sectors'] = [edge, (edge + .4) / 2, (edge + .4) / 2]
                _, log = screen(self.codes, self.info, self.plane)
                self.assertEqual(log['cells'], 0)

    def test_far_shore_does_not_veto_independent_semantic_support(self):
        self.entry['sectors'] = [4.5, 4.4, 4.6]
        self.plane['v'][:, :, 6:] = 2
        out, log = screen(self.codes, self.info, self.plane)
        self.assertEqual(log['cells'], 30)
        self.assertFalse(log['bodies'][0]['consistent_shore'])
        np.testing.assert_array_equal(out['w'], self.codes['w'])

    def test_missing_duplicate_and_dangling_ids(self):
        for rows in ([], [self.entry] * 2, [dict(self.entry, id=2)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                screen(self.codes, dict(self.info, bodies=rows), self.plane)

    def test_missing_or_inconsistent_counts_and_levels(self):
        for field, value in [('cells', 1), ('cells', 30.), ('level', .3), ('level', float('nan'))]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                screen(self.codes, dict(self.info, bodies=[dict(self.entry, **{field: value})]), self.plane)
        for total in (29, 30., None):
            with self.subTest(total=total), self.assertRaises(ValueError):
                screen(self.codes, dict(self.info, cells=total), self.plane)
        del self.entry['level']
        with self.assertRaises(ValueError):
            screen(self.codes, self.info, self.plane)

    def test_one_wrong_cell_cannot_hide_behind_correct_total(self):
        for name, invalid in [('w', 0), ('level', .401), ('level', np.nan), ('body', 0)]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                codes = {key: a.copy() for key, a in self.codes.items()}
                codes[name][1, 2] = invalid
                screen(codes, self.info, self.plane)

    def test_sparse_ids_correct_counts_and_stable_water(self):
        key = 1000000000
        self.codes['w'][0] = 2
        self.codes['body'][0] = key
        self.codes['level'][0] = 15.
        self.entry.update(cells=24, sectors=[])
        self.info['bodies'].append(dict(id=key, cells=6, level=15., source='inferred', sectors=[]))
        out, log = screen(self.codes, self.info, self.plane)
        self.assertEqual(log['cells'], sum(row['cells'] for row in log['bodies']))
        self.assertEqual(log['cells'], 6)
        self.assertEqual(log['bodies'][0]['id'], key)
        np.testing.assert_array_equal(out['level'][0], self.codes['level'][0])

    def test_dry_grid_has_no_records(self):
        self.codes['w'].fill(0)
        self.codes['body'].fill(0)
        self.codes['level'].fill(np.nan)
        _, log = screen(self.codes, dict(self.info, bodies=[], cells=0), self.plane)
        self.assertEqual(log['cells'], 0)
        self.assertEqual(log['bodies'], [])
