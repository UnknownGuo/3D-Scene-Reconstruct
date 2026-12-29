"""Independent retained-domain and W1 receipt invariants."""
from copy import deepcopy
import unittest

import numpy as np

from test_water_regions import plane, initial
from water_guard import screen
from water_review import check_screen


def split_pool(height, point=.0):
    y, x = np.indices((50, 50))
    columns = (x >= 5) & (x < 45)
    wet = columns & (y >= 5) & (y < 45)
    rim = columns & ((y == 4) | (y == 45))
    high = wet & (x >= 25)
    z = np.where(high, height, 0.)
    z[15, 15] = point
    return plane(z, wet, wet | rim), wet & ~high, high


class Levels(unittest.TestCase):
    def test_change_only_excluded_half(self):
        for point in (0., .45):
            for k in range(4):
                prior = None
                for h in (.98, .999, 1., 1.01, 1.75):
                    with self.subTest(h=h, turn=k, point=point):
                        p, kept, removed = split_pool(h, point)
                        p = {n:np.rot90(v, k) for n, v in p.items()}
                        kept, removed = np.rot90(kept, k), np.rot90(removed, k)
                        raw, receipt = initial(p)
                        guard, log = screen(raw, receipt, p)
                        for grid, book in ((raw, receipt), (guard, log)):
                            np.testing.assert_array_equal(grid['w'], kept*2)
                            np.testing.assert_array_equal(grid['body'], kept.astype(int))
                            np.testing.assert_array_equal(grid['level'][kept], 0.)
                            np.testing.assert_array_equal(grid['barrier'], removed)
                            self.assertEqual(book['cells'], 800)
                            row, = book['bodies']
                            self.assertEqual((row['inside_support'], row['level']), (800, 0.))
                            self.assertEqual(row['shore']['pairs'], 1)
                        check_screen(guard, log, p)
                        if prior is not None:
                            for key in ('level', 'w', 'body', 'barrier', 'un', 'disputed'):
                                np.testing.assert_array_equal(guard[key], prior[key])
                        prior = guard

    def test_confidence_and_counts_belong_to_retained_points(self):
        for right in (.98, 1., 1.75):
            p, kept, removed = split_pool(right)
            c, log = screen(*initial(p), p)
            row, = log['bodies']
            self.assertLess(row['edge_support'], 80)
            self.assertEqual(row['height_fit']['observations'], 800)
            self.assertEqual(row['height_fit']['kind'], 'interior_grid')
            self.assertEqual(row['height_fit']['mad_m'], 0.)
            self.assertEqual(row['height_fit']['outside'], 0)
            self.assertEqual(log['candidates'], 1600)
            self.assertEqual(log['blocked'], 800)
            self.assertEqual(log['partition']['version'], 2)
            self.assertEqual(log['partition']['reasons'][int(c['rejection'][removed][0])],
                             'inconsistent level')
            np.testing.assert_array_equal(c['rejection'] > 0, removed)
            np.testing.assert_array_equal(c['initial_body'], kept.astype(int))
            check_screen(c, log, p)

    def test_no_interior_and_no_remaining_interior(self):
        # Both CP03.1 omissions, including the reason assigned at each position.
        for count in (0, 2):
            z = np.zeros((6, 6))
            z[2, 3] = 4.
            valid = np.zeros_like(z, bool)
            valid[2, 2:2+count] = True
            p = plane(z, good=valid)
            raw, r = initial(p)
            check_screen(*screen(raw, r, p), p)
            self.assertEqual(r['cells'], 0)
            why = 'no remaining interior height support' if count else 'no interior height support'
            self.assertEqual(r['rejected'][-1], dict(reason=why, cells=36-count))
            if count:
                self.assertEqual(r['rejected'][0], dict(reason='inconsistent level', cells=2))
            np.testing.assert_array_equal(raw['barrier'], valid)
            np.testing.assert_array_equal(raw['un'], ~valid)
            reasons = np.asarray(r['partition']['reasons'])[raw['rejection']]
            np.testing.assert_array_equal(reasons, np.where(valid, 'inconsistent level', why))

    def test_few_consistent_interior_points_do_not_copy_dry_height(self):
        y, x = np.indices((15, 15))
        wet = (abs(y-7) <= 4) & (abs(x-7) <= 4)
        inside = wet & (y == 7)
        p = plane(np.where(wet, .1, .4), wet, inside | ~wet)
        grid, log = screen(*initial(p), p)
        np.testing.assert_array_equal(grid['level'][wet], np.float32(.1))
        self.assertEqual(log['bodies'][0]['source'], 'temporary')
        self.assertEqual(log['bodies'][0]['inside_support'], 9)
        check_screen(grid, log, p)

    def test_one_sided_censoring_does_not_justify_a_single_high_return(self):
        p, kept, _ = split_pool(1.75)
        p['z'][15, 15] = .65
        grid, log = screen(*initial(p), p)
        self.assertEqual(log['cells'], 799)
        self.assertTrue(grid['barrier'][15, 15])
        np.testing.assert_array_equal(grid['level'][kept & (grid['w'] > 0)], 0.)
        check_screen(grid, log, p)

    def test_validation_binds_position_and_measurement_receipt(self):
        p, kept, dropped = split_pool(1.)
        data, record = screen(*initial(p), p)
        check_screen(data, record, p)
        for name in ('rejection', 'initial_body'):
            with self.subTest(grid=name), self.assertRaises(ValueError):
                check_screen(dict(data, **{name:np.roll(data[name], 1, axis=0)}), record, p)
        for key, bad in (('version', 99), ('reasons', [])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                changed = deepcopy(record)
                changed['partition'][key] = bad
                check_screen(data, changed, p)
        for field in ('observations', 'outside', 'mad_m', 'kind'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                changed = deepcopy(record)
                changed['bodies'][0]['height_fit'][field] = -1
                check_screen(data, changed, p)
        for name in ('candidates', 'blocked', 'before'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                check_screen(data, dict(record, **{name:record[name]-1}), p)
        changed = deepcopy(record)
        changed['rejected'][0]['reason'] = 'small component'
        with self.assertRaises(ValueError):
            check_screen(data, changed, p)

    def test_each_candidate_has_one_disposition_after_screen(self):
        y, x = np.indices((12, 32))
        dam = x == 12
        missing = dam & (y == 6)
        small = (x == 31) & (y < 6)
        p = plane(4.*dam, (x < 25) | small, ~missing)
        p['v'][x > 12, 7] = 0
        p['good'][x >= 25] = False
        raw, receipt = initial(p)
        guard, ledger = screen(raw, receipt, p)
        again, doc = screen(guard, ledger, p)
        check_screen(again, doc, p)
        for w, r in ((raw, receipt), (guard, ledger), (again, doc)):
            names = np.asarray(r['partition']['reasons'])[w['rejection']]
            np.testing.assert_array_equal(names == 'small component', small)
            np.testing.assert_array_equal(names == 'unknown crest gap', missing)
            np.testing.assert_array_equal(names == 'elevated barrier', dam & ~missing)
            np.testing.assert_array_equal(w['initial_body'], raw['body'])
            self.assertEqual(r['cells']+sum(e['cells'] for e in r['rejected']), r['candidates'])
        np.testing.assert_array_equal(guard['disputed'], (x > 12) & (x < 25))
        np.testing.assert_array_equal(guard['un'], missing | small)
        np.testing.assert_array_equal(again['disputed'], guard['disputed'])

    def test_high_dry_wall_cannot_set_the_wet_level(self):
        y, x = np.indices((33, 40))
        wet = (x >= 4) & (x < 36) & (y >= 4) & (y < 29)
        strip = (x >= 4) & (x < 36) & (y == 3)
        for h in (1., 1.75):
            for report_dry in (False, True):
                for shift in (1.75, 3., 5.):
                    p = plane(np.where(wet, h, h+shift), wet | strip)
                    if report_dry:
                        p['v'][~(wet | strip)] = [8, 0, 8, 8, 0, 0, 0, 0]
                    raw, doc = initial(p)
                    final, receipt = screen(raw, doc, p)
                    check_screen(final, receipt, p)
                    np.testing.assert_array_equal(final['w'] > 0, wet)
                    np.testing.assert_array_equal(final['level'][wet], np.float32(h))
                    np.testing.assert_array_equal(final['barrier'], strip)

    def test_reliable_bank_limit_requires_a_connected_lower_group(self):
        y, x = np.indices((50, 50))
        band = (x >= 5) & (x < 45)
        wet = band & (y >= 5) & (y < 45)
        pair = ((y == 4) | (y == 45)) & band
        lower = wet & (x < 21)
        for z in (.98, .999, 1., 1.75):
            p = plane(np.where(wet & ~lower, z, 0.), wet, wet | pair)
            grid, receipt = screen(*initial(p), p)
            check_screen(grid, receipt, p)
            np.testing.assert_array_equal(grid['w'] > 0, lower)
            np.testing.assert_array_equal(grid['level'][lower], 0.)
            self.assertEqual(receipt['bodies'][0]['inside_support'], 640)
        # The low observations are interior to the higher mode. They
        # cannot establish a shoreline or an inferred level there.
        core = wet & (abs(x-24) < 9) & (abs(y-24) < 9)
        p = plane(np.where(wet & ~core, .98, 0.), wet, wet | pair)
        grid, receipt = screen(*initial(p), p)
        check_screen(grid, receipt, p)
        self.assertFalse(np.any(grid['w'] == 2))

    def test_partial_terrace_must_not_fit_from_the_higher_dry_step(self):
        y, x = np.indices((25, 26))
        a, b = x < 12, x > 13
        for h in (4., 4.3, 4.6):
            for n in (11, 12, 24, 25):
                vote = a | b | ((x == 12) & (y < n))
                z = np.where(a | b, 1.75*b, np.where(x == 13, h, 4.))
                p = plane(z, vote)
                p['v'][~vote] = [8, 0, 8, 8, 0, 0, 0, 0]
                data, ledger = screen(*initial(p), p)
                check_screen(data, ledger, p)
                np.testing.assert_array_equal(data['w'] > 0, a | b)
                np.testing.assert_array_equal(data['level'][a], 0.)
                np.testing.assert_array_equal(data['level'][b], 1.75)
                np.testing.assert_array_equal(data['barrier'], vote & ~(a | b))
                self.assertEqual(ledger['cells'], 600)

    def test_no_height_is_not_a_measurement_from_the_other_side(self):
        y, x = np.indices((10, 25))
        left, right = x < 12, x > 12
        for good in (x <= 12, np.ones_like(left)):
            p = plane(np.where(x == 12, 4., .30*right), good=good)
            grid, ledger = screen(*initial(p), p)
            check_screen(grid, ledger, p)
            np.testing.assert_array_equal(grid['w'] > 0, left | (right & good))
            np.testing.assert_array_equal(grid['un'], right & ~good)
            np.testing.assert_array_equal(grid['level'][left], 0.)
            if good.all():
                np.testing.assert_array_equal(grid['level'][right], np.float32(.30))
                self.assertEqual([r['cells'] for r in ledger['bodies']], [120, 120])
            else:
                self.assertTrue(np.isnan(grid['level'][right]).all())
                reasons = np.asarray(ledger['partition']['reasons'])[grid['rejection']]
                np.testing.assert_array_equal(reasons == 'no interior height support', right)

    def test_representable_bound_and_isolated_conflict(self):
        from scene_pipeline.water_regions import _retained_level
        samples = np.linspace(-.55, .58, 101, dtype='f').astype(float)
        for shift in (-9., -1., 0., .4, 1., 10.):
            z = samples+shift
            level, evidence = _retained_level(z)
            stored = float(np.float32(level))
            self.assertLessEqual(float(max(z)), stored+.47)
            self.assertGreaterEqual(float(min(z)), stored-1.2)
            self.assertFalse(evidence['conflict'])
        for z in (np.r_[np.zeros(33), .8], np.r_[np.zeros(33), 2.]):
            level, evidence = _retained_level(z)
            self.assertEqual(level, 0.)
            self.assertTrue(evidence['conflict'])
            self.assertEqual(evidence['outside'], 1)
