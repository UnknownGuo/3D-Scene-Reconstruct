"""Independent failure controls for W1 re-screening and W2 binding."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from coreio import save
from observation import persist
from scene_pipeline.water_ledger import check_partition
from scene_pipeline.water_regions import voted_water
from test_water_levels import split_pool
from test_water_regions import plane, initial
from test_water_pools import project
import test_water_binding as binding
from water_guard import screen
import water_review as review


class Retained(unittest.TestCase):
    def test_missing_returns_do_not_change_the_observed_bank_constraint(self):
        for high, cap in ((.98, 0.), (.999, .47), (1., .49)):
            for drop in (0, 8, 9, 19, 20):
                for k in range(4):
                    with self.subTest(high=high, coast=cap, n=drop, turn=k):
                        p, left, right = split_pool(high)
                        p['z'][~(left | right)] = cap
                        p['good'][15, 5:5+drop] = False
                        p = {key: np.rot90(field, k) for key, field in p.items()}
                        raw, record = initial(p)
                        w, report = screen(raw, record, p)
                        review.check_screen(w, report, p)
                        np.testing.assert_array_equal(w['w'] > 0, np.rot90(left, k))
                        np.testing.assert_array_equal(w['level'][np.rot90(left, k)], 0.)
                        self.assertEqual(report['bodies'][0]['height_fit']['observations'], 800-drop)

    def test_do_not_call_an_inland_core_or_an_unobserved_pass_a_level_bound(self):
        p, left, right = split_pool(.98)
        y, x = np.indices(left.shape)
        core = (abs(y-24) < 9) & (abs(x-24) < 9)
        wet = left | right
        p['z'][wet] = .98
        p['z'][core] = 0.
        for valid in (p['good'], p['good'] & (~left | (x < 12) | core)):
            w, report = screen(*initial(dict(p, good=valid)), dict(p, good=valid))
            b, = report['bodies']
            self.assertFalse(b['height_fit']['bank_bound_used'])
            np.testing.assert_array_equal(w['w'], 4*wet)
            np.testing.assert_array_equal(w['level'][wet], np.float32(.98))

    def test_disagreeing_singleton_prevents_stable_even_with_two_banks(self):
        p, left, right = split_pool(.98)
        p['z'][15, 25] = .65
        p['z'][~(left | right)] = .15
        w, r = screen(*initial(p), p)
        b, = r['bodies']
        self.assertEqual((b['cells'], b['shore']['pairs'], b['level']), (801, 1, 0.))
        self.assertTrue(b['height_fit']['conflict'])
        self.assertEqual(b['source'], 'temporary')
        self.assertEqual(b['height_fit']['outside'], 1)
        self.assertFalse((w['w'] == 2).any())

    def test_stale_temporary_level_is_rejected_before_any_publication(self):
        p = plane(np.zeros((6, 6)))
        grid, doc = initial(p)
        second = screen(grid, doc, p)
        for w, r in ((grid, doc), second):
            with self.assertRaises(ValueError):
                screen(w, r, dict(p, z=p['z']+7))
            with self.assertRaises(ValueError):
                screen(dict(w, level=w['level']+.125),
                       dict(r, bodies=[dict(r['bodies'][0], level=.125)]), p)
            with self.assertRaises(ValueError):
                row = r['bodies'][0]
                screen(w, dict(r, bodies=[dict(row, height_fit=dict(row['height_fit'], mad_m=5.))]), p)

    def test_partition_does_not_reuse_a_disputed_number(self):
        p = plane(np.zeros((6, 13)))
        p['v'][:, 7:, 7] = 0
        p['v'][:, 6] = [12, 0, 12, 12, 10, 2, 10, 10]
        w, doc = screen(*initial(p), p)
        self.assertEqual(doc['disputed_cells'], 36)
        w['initial_body'][:, 7:] = 1
        doc['rejected'][0]['id'] = 1
        with self.assertRaises(ValueError):
            check_partition(w, doc, voted_water(p['v']))
        with self.assertRaises(ValueError):
            screen(w, doc, p)

    def test_each_partition_check_rejects_a_damaged_receipt(self):
        p, kept, lost = split_pool(1.)
        raw, report = screen(*initial(p), p)
        for cause in ('fields', 'version', 'ids', 'negative', 'reason', 'outside',
                      'count', 'veto', 'bool', 'missing', 'unsupported', 'candidates'):
            with self.subTest(cause=cause):
                w, r = deepcopy((raw, report))
                if cause == 'fields':
                    del w['rejection']
                if cause == 'version':
                    r['partition']['version'] = 99
                if cause == 'ids':
                    w['initial_body'] = w['initial_body'].astype(float)
                if cause == 'negative':
                    w['initial_body'][0, 0] = -1
                if cause == 'reason':
                    w['rejection'][lost] = 255
                if cause == 'outside':
                    w['rejection'][0, 0] = 1
                if cause == 'count':
                    r['rejected'][0]['cells'] -= 1
                if cause == 'veto':
                    w['barrier'][lost] = False
                if cause == 'bool':
                    r['rejected'][0]['cells'] = True
                if cause == 'missing':
                    r['rejected'] = []
                if cause == 'unsupported':
                    r['rejected'][0]['reason'] = 'undocumented'
                if cause == 'candidates':
                    r['candidates'] -= 1
                with self.assertRaises(ValueError):
                    check_partition(w, r, voted_water(p['v']))

    def test_stable_growth_reserves_disputed_parent_ids(self):
        y, x = np.indices((50, 80))
        main = (x >= 5) & (x < 45) & (y >= 5) & (y < 45)
        claim = (x == 45) & (y >= 10) & (y < 22)
        rim = ((y == 4) | (y == 45)) & (x >= 5) & (x < 45)
        other = (x >= 61) & (x < 67) & (y >= 12) & (y < 18)
        no = np.zeros_like(main)
        p = plane(0.*main, main | other, main | other | rim | claim)
        p['v'][other, 7] = 0
        p['v'][claim] = [12, 0, 12, 12, 10, 2, 10, 10]
        w, doc = screen(*initial(p), p)
        review.check_screen(w, doc, p)
        np.testing.assert_array_equal(w['w'], 2*main)
        np.testing.assert_array_equal(w['disputed'], other)
        h = np.where(main, np.nan, 0.).astype('f')
        a = dict(w=w['w'], level=w['level'], ambig=w['un'], src=(~main).astype('u1'), h=h, a=h, cls=main*6)
        scores = np.zeros(x.shape+(7,), 'f')
        grid = dict(num=12+no, agree=12+no, vote=scores)
        parts = a, w, p, grid, no, no
        raw, groups = project(parts)
        delta, plans = review.classify(*parts, raw, groups)
        np.testing.assert_array_equal(delta['add'], claim)
        _, child, _ = review.update(a, w, dict(direct=no, reason=no.astype('u1')),
                                    p, grid, dict(scores=scores), delta)
        rows = review.body_records(w, doc, child, delta, plans, raw['groups'])
        np.testing.assert_array_equal(child['body'], main+3*claim)
        self.assertEqual(rows[1]['parent_body'], 1)
        self.assertEqual(rows[1]['id'], 3)
        np.testing.assert_array_equal(child['initial_body'], main+2*other)

class Disks(unittest.TestCase):
    def setUp(self):
        # Use the on-disk collector and checker, substituting only imagery.
        f = self.fixture = binding.BindingTests('test_collect_and_plan')
        self.addCleanup(f.doCleanups)
        f.setUp()

    def test_production_does_not_promote_a_legacy_plan(self):
        f = self.fixture
        self.assertEqual(f.plan()[0]['add'].sum(), 12)
        dest = f.root.parent/'child'
        with self.assertRaisesRegex(ValueError, 'partition'):
            review.run(f.root, dest, 'rays')
        self.assertFalse(dest.exists())

    def test_reprojection_does_not_restore_missing_parent_evidence(self):
        import water_consensus as wc
        f = self.fixture
        y, x = np.indices((6, 8))
        wet = x < 6
        p = plane(x*0., wet)
        p['v'][~wet] = [12, 0, 12, 12, 10, 2, 10, 10]
        parent, record = screen(*initial(p), p)
        direct = np.zeros_like(wet)
        grid = dict(num=12+x*0, agree=12+x*0)
        for index, (strip, level) in enumerate(((False, 0.), (False, .75), (True, .75), (True, 0.))):
            w, r = deepcopy((parent, record))
            w['level'][wet] = level
            r['bodies'][0]['level'] = level
            if strip:
                del w['initial_body'], w['rejection'], r['partition']
                for name in ('height_fit', 'sam2', 'ade2', 'positive_views', 'inside_support', 'edge_support'):
                    del r['bodies'][0][name]
            for dest in (f.base, f.source):
                for name, data in (('water', w), ('plane', p), ('grid', grid)):
                    persist(dest/(name+'.npz'), **data)
                save(dest/'water.json', r)
            np.save(f.base/'built.npy', direct)
            persist(f.base/'materials.npz', direct=direct)
            a = dict(w=w['w'], level=w['level'], ambig=direct, src=(~wet).astype('u1'))
            persist(f.base/'land.npz', **a)
            parts = a, w, p, grid, direct, direct
            votes = project(parts)[0]
            readings = {k:v for k, v in votes.items() if k not in ('groups', 'level')}
            views = [[n, 48, 48, 48] for n in f.names]
            drivers = wc.drivers()
            tag = 'case'+str(index)
            with patch.object(wc, 'X', f.work), patch.object(wc, 'drivers', return_value=drivers), \
                    patch.object(wc, 'Scene'), patch.object(wc, 'projected', return_value=(readings, views)):
                wc.collect('site', 'base', tag)
            with self.subTest(strip=strip, level=level):
                if strip or level:
                    with self.assertRaises(ValueError):
                        review.plan(f.root, tag)
                    with self.assertRaises(ValueError):
                        review.check_screen(w, r, p)
                else:
                    delta = review.plan(f.root, tag)[0]
                    np.testing.assert_array_equal(delta['add'], ~wet)
                    np.testing.assert_array_equal(delta['plane'], 0.)

    def test_an_old_measured_lock_can_be_viewed_without_becoming_a_write_grant(self):
        p, _, _ = split_pool(1.)
        raw, record = initial(p)
        self.assertEqual(raw['w'].max(), 2)
        del raw['initial_body'], raw['rejection'], record['partition']
        for row in record['bodies']:
            row.pop('height_fit')
        data, book = screen(raw, record, p)
        self.assertEqual(book['cells'], 800)
        self.assertNotIn('partition', book)
        with self.assertRaises(ValueError):
            review.check_screen(data, book, p)
        with self.assertRaises(ValueError):
            screen(raw, record, dict(p, z=p['z']+1))
