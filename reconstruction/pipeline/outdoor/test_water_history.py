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

    def test_legacy_plan_cannot_authorize_a_child_during_replay(self):
        import check_water_review as reader
        f = self.fixture
        delta, items, ref, *_ = f.plan()
        proof = dict(tag='rays', record=ref, detail=items)
        with self.assertRaisesRegex(ValueError, 'partition'):
            reader.replay(f.root, f.work/'child', proof, delta, {}, {})

    def test_guard_requires_a_reproducible_partition_before_assembly(self):
        from coreio import fingerprint
        from types import SimpleNamespace
        import water_guard as guard
        from observation import arrays

        f = self.fixture
        p = plane(np.zeros((6, 6)))
        w, receipt = initial(p)
        persist(f.source/'water.npz', **w)
        persist(f.source/'semantic_votes.npz', scores=f.parts[3]['vote'])
        save(f.source/'domain.json', {})
        save(f.source/'evidence.json', {})
        save(f.root/'source.json', dict(files=[], digest=fingerprint([])))
        save(f.base/'qa.json', {})
        (f.base/'Scene.blend').write_bytes(b'fixture')

        class AtAssembly(Exception):
            pass

        for kind in ('unsupported', 'stale', 'original'):
            dest = f.work/kind
            dest.mkdir()
            data, ledger = deepcopy((w, receipt))
            if kind == 'unsupported':
                del data['initial_body'], data['rejection'], ledger['partition']
                del ledger['bodies'][0]['height_fit']
            persist(f.source/'plane.npz', **dict(p, z=p['z']+7*(kind != 'original')))
            persist(f.source/'water.npz', **data)
            save(f.source/'water.json', ledger)
            with patch.object(guard, 'Scene', return_value=SimpleNamespace(out=dest/'map')), \
                    patch.object(guard.builders, 'build', side_effect=AtAssembly) as build:
                with self.assertRaises(AtAssembly if kind == 'original' else ValueError):
                    guard.operate(f.root, dest)
            if kind == 'original':
                build.assert_called_once()
                self.assertTrue((dest/'map/water.json').is_file())
                np.testing.assert_array_equal(arrays(dest/'map/water.npz')['level'], 0.)
            else:
                build.assert_not_called()
                self.assertFalse((dest/'map/water.json').exists())
                self.assertFalse((dest/'map/water.npz').exists())


class RegionalFit(unittest.TestCase):
    def test_one_component_supplies_samples_despite_sparse_complete_crossings(self):
        for k in range(4):
            for cause in ('north', 'column', 'scattered'):
                for n in (8, 9, 12):
                    for h, cap in ((.98, .47), (1., .49)):
                        with self.subTest(k=k, mask=cause, n=n, h=h):
                            p, kept, right = split_pool(h)
                            p['z'][~(kept | right)] = cap
                            if cause == 'north':
                                p['good'][35, 19] = False
                                p['good'][4, 5:5+n] = False
                            elif cause == 'column':
                                p['good'][5:45, 5:5+n] = False
                            else:
                                ii = np.arange(n)
                                high = 10+3*ii, 5+ii
                                p['z'][high] = h
                                kept[high] = False
                            q = {key: np.rot90(value, k) for key, value in p.items()}
                            water, book = screen(*initial(q), q)
                            review.check_screen(water, book, q)
                            row, = book['bodies']
                            self.assertEqual(row['level'], 0.)
                            self.assertTrue(row['height_fit']['bank_bound_used'])
                            np.testing.assert_array_equal(water['w'] > 0, np.rot90(kept, k))
                            np.testing.assert_array_equal(water['level'][water['w'] > 0], 0.)

    def test_separated_measurements_restrict_confidence_without_inventing_a_cut(self):
        for delta in (.30, .95):
            p, left, right = split_pool(delta)
            p['good'][5:45, 5:16] = False
            p['z'][~(left | right)] = .49
            g, r = screen(*initial(p), p)
            review.check_screen(g, r, p)
            row, = r['bodies']
            self.assertEqual(row['height_fit']['separated'], delta == .95)
            self.assertEqual(row['source'], 'temporary' if delta == .95 else 'inferred')
            np.testing.assert_array_equal(g['w'] > 0, left | right)
            self.assertFalse(g['barrier'].any())

    def test_insufficient_connected_evidence_cannot_raise_confidence(self):
        p, left, right = split_pool(.98)
        p['good'][left] = False
        p['good'][10:21, 15] = True
        p['z'][~(left | right)] = .47
        g, r = screen(*initial(p), p)
        row, = r['bodies']
        self.assertEqual(row['source'], 'temporary')
        self.assertFalse(row['height_fit']['bank_bound_used'])
        self.assertTrue(row['height_fit']['bank_conflict'])
        self.assertTrue(row['height_fit']['conflict'])
        np.testing.assert_array_equal(g['w'], 4*(left | right))

    def test_both_visible_banks_below_every_return_prevent_stable_promotion(self):
        # No measurement on the low side. Never infer its missing value.
        for h, cap in ((.98, .47), (1., .49)):
            p, left, right = split_pool(h)
            p['good'][left] = False
            p['z'][~(left | right)] = cap
            g, r = screen(*initial(p), p)
            row, = r['bodies']
            self.assertEqual(row['source'], 'temporary')
            self.assertTrue(row['height_fit']['bank_conflict'])
            self.assertFalse(row['height_fit']['bank_bound_used'])
            np.testing.assert_array_equal(g['w'], 4*(left | right))
            np.testing.assert_array_equal(g['level'][left | right], np.float32(h))

    def test_near_contact_cannot_be_drowned_out_by_higher_terrain(self):
        for k in range(4):
            for high, cap, background in ((.98, .47, 1.75), (1., .49, 2.), (.95, 0., 1.25)):
                for source in ('absent', 'full', 'low'):
                    with self.subTest(k=k, h=high, cap=cap, z=background, sample=source):
                        p, left, right = split_pool(high)
                        wet = left | right
                        p['good'][~wet] = True
                        p['z'][~wet] = background
                        p['z'][[4, 45], 5:45] = cap
                        if source == 'absent':
                            p['good'][left] = False
                        if source == 'full':
                            p['z'][left] = high
                        q = {key:np.rot90(value, k) for key, value in p.items()}
                        w, report = screen(*initial(q), q)
                        review.check_screen(w, report, q)
                        b, = report['bodies']
                        if source == 'low':
                            np.testing.assert_array_equal(w['w'] > 0, np.rot90(left, k))
                            self.assertEqual(b['level'], 0.)
                        else:
                            self.assertTrue(b['height_fit']['bank_conflict'])
                            self.assertEqual(b['source'], 'temporary')
                            np.testing.assert_array_equal(w['w'], 4*np.rot90(wet, k))
                            np.testing.assert_array_equal(w['level'][w['w'] > 0], np.float32(high))

    def test_a_measurement_group_needs_twelve_on_each_side_of_the_gap(self):
        from scene_pipeline.water_regions import _retained_level
        for n in (10, 11, 12, 13):
            for k in (n, 32-n):
                _, evidence = _retained_level(np.r_[np.zeros(k), np.ones(32-k)])
                self.assertEqual(evidence['separated'], n >= 12)
            p, left, right = split_pool(.98)
            p['good'][left | right] = False
            p['z'][~(left | right)] = .2
            p['good'][15, 5:45] = True
            p['z'][15, 5:45] = np.r_[np.zeros(10), np.full(10, .08),
                                     np.full(n, .56), np.ones(20-n)]
            w, doc = screen(*initial(p), p)
            review.check_screen(w, doc, p)
            row, = doc['bodies']
            self.assertEqual(row['height_fit']['observations'], 20+n)
            self.assertEqual(row['height_fit']['separated'], n >= 12)
            self.assertAlmostEqual(row['level'], .09, places=6)
            self.assertEqual(row['source'], 'temporary' if n >= 12 else 'inferred')

    def test_supported_strip_needs_measurements_near_both_margins(self):
        p, left, right = split_pool(.98)
        p['good'][left] = False
        p['z'][~(left | right)] = .47
        p['good'][5:17, 15] = True
        w, doc = screen(*initial(p), p)
        row, = doc['bodies']
        self.assertFalse(row['height_fit']['bank_bound_used'])
        np.testing.assert_array_equal(w['w'], 4*(left | right))

    def test_subminimum_strip_cannot_discard_the_rest_of_the_surface(self):
        y, x = np.indices((30, 50))
        wet = (x >= 5) & (x < 45) & (y >= 5) & (y < 25)
        banks = (x >= 5) & (x < 45) & ((y == 4) | (y == 25))
        p = plane(np.where(wet, .98*(x != 5), .47), wet, wet | banks)
        w, doc = screen(*initial(p), p)
        self.assertEqual(len(doc["bodies"]), 1)
        row, = doc['bodies']
        self.assertFalse(row['height_fit']['bank_bound_used'])
        np.testing.assert_array_equal(w['w'], 4*wet)

    def test_more_background_cannot_erase_a_supported_cropped_side(self):
        for h, cap in ((.98, 0.), (.98, .47), (1., .49)):
            for extra in (False, True):
                for k in range(4):
                    p, left, right = split_pool(h)
                    wet = left | right
                    p['z'][~wet] = 1.75
                    if extra:
                        p['good'][~wet] = True
                    p['z'][[4, 45], 5:45] = cap
                    p['good'][35, 19] = False
                    if cap:
                        p['z'][10:12, 15] = [.33, .66]
                        left[11, 15] = False
                    q = {key:np.rot90(value, k) for key, value in p.items()}
                    w, doc = screen(*initial(q), q)
                    review.check_screen(w, doc, q)
                    np.testing.assert_array_equal(w['w'] > 0, np.rot90(left, k))
                    np.testing.assert_array_equal(w['level'][w['w'] > 0], 0.)


class SparseMargin(unittest.TestCase):
    def test_sparse_true_shore_and_conflict_are_independent_of_background_count(self):
        for k in range(4):
            for n in (9, 11, 12):
                for coast in (.2, .4, .8):
                    for background in (None, .1, 1.75, -1.):
                        with self.subTest(turn=k, n=n, coast=coast, far=background):
                            p, l, r = split_pool(1.)
                            wet = l | r
                            good = p['good']
                            z = p['z']
                            z[wet] = .1
                            z[~wet] = background or 0.
                            good[:] = ~wet & (background is not None)
                            good[22, 8:8+n] = True
                            good[5:45, [4, 45]] = False
                            good[[4, 45], 5:11] = False
                            good[[4, 45], 11:45] = True
                            z[[4, 45], 11:45] = coast
                            q = {key:np.rot90(value, k) for key, value in p.items()}
                            w, doc = screen(*initial(q), q)
                            review.check_screen(w, doc, q)
                            keep = (coast < .8 or n >= 12)
                            np.testing.assert_array_equal(w['w'], 4*np.rot90(wet, k)*keep)
                            if keep:
                                self.assertEqual(doc['bodies'][0]['inside_support'], n)
                                np.testing.assert_array_equal(w['level'][w['w'] > 0], np.float32(.1))

    def test_shorter_opposed_sides_have_support_even_beside_long_high_banks(self):
        y, x = np.indices((34, 154))
        wet = (x >= 5) & (x < 149) & (y >= 5) & (y < 29)
        good = ~wet | ((y == 14) & (x >= 8) & (x < 19))
        z = np.where(wet, .1, 1.75)
        z[:, [4, 149]] = .2
        p = plane(z, wet, good)
        w, r = screen(*initial(p), p)
        np.testing.assert_array_equal(w['w'], 4*wet)
        np.testing.assert_array_equal(w['level'][wet], np.float32(.1))
        self.assertEqual(r['bodies'][0]['shore']['pairs'], 1)

    def test_low_island_is_not_a_dry_upper_bound(self):
        y, x = np.indices((50, 50))
        inside = (y >= 5) & (y < 45) & (x >= 5) & (x < 45)
        island = (y >= 21) & (y < 30) & (x >= 21) & (x < 30)
        wet = inside & ~island
        p = plane(np.where(island, 0., 1.), wet)
        w, r = screen(*initial(p), p)
        review.check_screen(w, r, p)
        np.testing.assert_array_equal(w['w'], 2*wet)
        np.testing.assert_array_equal(w['level'][wet], 1.)
        fit = r['bodies'][0]['height_fit']
        self.assertFalse(fit['bank_bound_used'] or fit['bank_conflict'])

    def test_a_bank_conflict_may_first_appear_after_censoring(self):
        p, low, high = split_pool(.98)
        p['z'][low] = -.4
        p['z'][20, 24] = .89
        p['z'][~(low | high)] = .47
        w, doc = screen(*initial(p), p)
        review.check_screen(w, doc, p)
        high[20, 24] = True
        np.testing.assert_array_equal(w['w'], 4*high)
        np.testing.assert_array_equal(w['level'][high], np.float32(.98))
        fit = doc['bodies'][0]['height_fit']
        self.assertFalse(fit['separated'])
        self.assertTrue(fit['bank_conflict'] and fit['conflict'])

    def test_without_direct_exterior_contacts_neither_an_island_nor_a_hill_sets_the_level(self):
        y, x = np.indices((50, 50))
        inside = (y >= 5) & (y < 45) & (x >= 5) & (x < 45)
        permanent = (abs(y-25) < 9) & (abs(x-25) < 9)
        far = (x < 4) | (x > 45) | (y < 4) | (y > 45)
        for other in (permanent, far, permanent | far):
            wet = inside & ~permanent
            known = (y == 10) & (x >= 5) & (x < 14)
            for high in (-1.75, 1.75):
                p = plane(np.where(wet, .1, high), wet, other | known)
                w, doc = screen(*initial(p), p)
                review.check_screen(w, doc, p)
                np.testing.assert_array_equal(w['w'], 4*wet)
                np.testing.assert_array_equal(w['level'][wet], np.float32(.1))
                self.assertEqual(doc['bodies'][0]['shore']['pairs'], 0)

    def test_one_spike_does_not_give_the_longer_side_control_of_a_sparse_pool(self):
        y, x = np.indices((34, 154))
        wet = (x >= 5) & (x < 149) & (y >= 5) & (y < 29)
        measured = (y == 14) & (x >= 8) & (x < 17)
        spike = (y == 14) & (x == 8)
        for h in (-1.5, .8, 2.1):
            z = np.where(wet, .1, 1.75)
            z[spike] = h
            z[:, [4, 149]] = .2
            p = plane(z, wet, ~wet | measured)
            w, r = screen(*initial(p), p)
            review.check_screen(w, r, p)
            np.testing.assert_array_equal(w['w'], 4*(wet & ~spike))
            np.testing.assert_array_equal(w['level'][wet & ~spike], np.float32(.1))
            self.assertEqual(r['bodies'][0]['inside_support'], 8)


class ExteriorSupport(unittest.TestCase):
    def test_remote_height_cannot_trigger_a_sparse_conflict_without_a_shore(self):
        y, x = np.indices((50, 50))
        points = ([0.]*3+[1.2]*3, [0.]*4+[.35, .66]+[.99]*4, [.04]*5+[.92]*7, [0.]*8+[.98]*8)
        for z0 in points:
            for island in (False, True):
                inside = (y >= 5) & (y < 45) & (x >= 5) & (x < 45)
                hole = (abs(y-29) < 6) & (abs(x-28) < 6) & island
                retained = inside & ~hole
                observed = (y == 10) & (x >= 8) & (x < 8+len(z0))
                for band in (None, .1, 1.75, -1.):
                    z = np.full(x.shape, band or 0.)
                    z[observed] = z0
                    valid = observed.copy()
                    if band is not None:
                        valid |= hole if island else ((y == 3) & (x == 10))
                    p = plane(z, retained, valid)
                    w, r = screen(*initial(p), p)
                    review.check_screen(w, r, p)
                    self.assertTrue(w['w'].any())
                    self.assertFalse(any(e['reason'] == 'shore conflicts with sparse interior' for e in r['rejected']))
                    if band is None:
                        baseline = w
                    else:
                        for name, expected in baseline.items():
                            np.testing.assert_array_equal(w[name], expected)

    def test_inland_low_island_cannot_hide_a_conflicting_exterior(self):
        y, x = np.indices((50, 50))
        inside = (y >= 5) & (y < 45) & (x >= 5) & (x < 45)
        island = (y >= 19) & (y < 32) & (x >= 19) & (x < 32)
        wet = inside & ~island
        z = np.where(wet, 1., np.where(island, -1.2, .2))
        p = plane(z, wet)
        w, doc = screen(*initial(p), p)
        review.check_screen(w, doc, p)
        np.testing.assert_array_equal(w['w'], 4*wet)
        self.assertTrue(doc['bodies'][0]['height_fit']['bank_conflict'])
        np.testing.assert_array_equal(w['level'][wet], 1.)

    def test_a_distant_measured_strip_needs_a_connection_to_direct_contacts(self):
        from scene_pipeline.water_regions import _level_margin
        y, x = np.indices((20, 24))
        use = (x >= 4) & (x < 20) & (y >= 4) & (y < 16)
        top = (x >= 4) & (x < 20) & (y == 3)
        behind = (x >= 4) & (x < 20) & (y == 1)
        link = (x == 12) & (y == 2)
        dry = top | behind | link
        np.testing.assert_array_equal(_level_margin(use, use, dry), top | link | (behind & (x == 12)))
        np.testing.assert_array_equal(_level_margin(use, use, dry & ~link), top)
        np.testing.assert_array_equal(_level_margin(use, use & (y == 7) & (x < 15), dry), top)

    def test_sparse_level_limit_is_not_the_wider_geometric_contact_band(self):
        y, x = np.indices((50, 50))
        wet = (x >= 5) & (x < 45) & (y >= 5) & (y < 45)
        known = ~wet | ((y == 10) & (x >= 8) & (x < 17))
        for offset in (.46, .48, .51, .53):
            for sign in (-1, 1):
                p = plane(np.where(wet, 0., sign*offset), wet, known)
                w, r = screen(*initial(p), p)
                review.check_screen(w, r, p)
                np.testing.assert_array_equal(w['w'], 4*wet*(offset == .46))


class LevelWitness(unittest.TestCase):
    def verify(self, p, expected, height, *, conflict=False):
        for k in range(4):
            q = {name:np.rot90(value, k) for name, value in p.items()}
            w, r = initial(q)
            guarded, receipt = screen(w, r, q)
            review.check_screen(guarded, receipt, q)
            for grid, doc in ((w, r), (guarded, receipt)):
                mask = np.rot90(expected, k)
                self.assertEqual(len(doc['bodies']), 1)
                np.testing.assert_array_equal(grid['w'] > 0, mask)
                np.testing.assert_array_equal(grid['level'][mask], np.float32(height))
                if conflict:
                    self.assertTrue(doc['bodies'][0]['height_fit']['bank_conflict'])
                    np.testing.assert_array_equal(grid['w'][mask], 4)

    def test_remote_ground_cannot_erase_conflicting_lower_banks(self):
        y, x = np.indices((50, 50))
        pool = (y >= 5) & (y < 45) & (x >= 5) & (x < 45)
        low = ((y == 4) | (y == 45)) & (x >= 5) & (x < 45)
        side = ((x == 4) | (x == 45)) & (y >= 24) & (y < 44)
        island = (y >= 10) & (y < 17) & (x >= 10) & (x < 20)
        remote = (x == 3) & (y >= 7) & (y < 22)
        for kind in ('missing', 'strip', 'hidden', 'island'):
            wet = pool & ~(island & (kind == 'island'))
            extra = (island if kind == 'island' else remote) & (kind != 'missing')
            z = np.where(wet, .98, np.where(side, 1.1, np.where(low, .2, -.3)))
            p = plane(z, wet, wet | low | side | extra)
            if kind == 'hidden':
                p['v'][remote] = [8, 8, 0, 0, 0, 0, 0, 0]
            self.verify(p, wet, .98, conflict=True)

    def test_remote_lower_returns_cannot_move_a_supported_cut(self):
        y, x = np.indices((50, 50))
        wet = (y >= 5) & (y < 45) & (x >= 5) & (x < 45)
        low = ((y == 4) | (y == 45)) & (x >= 5) & (x < 45)
        extra = (x == 3) & (y >= 7) & (y < 43)
        for visible in (False, True):
            z = np.where(wet, np.where(x < 19, .1, 1.08), np.where(low, .2, -.3))
            self.verify(plane(z, wet, wet | low | (extra & visible)), wet & (x < 19), .1)

    def test_sparse_interior_still_has_a_usable_direct_pair(self):
        y, x = np.indices((34, 158))
        wet = (y >= 5) & (y < 29) & (x >= 5) & (x < 153)
        side = ((x == 4) | (x == 153)) & (y >= 5) & (y < 29)
        high = ((y == 4) | (y == 29)) & (x >= 5) & (x < 153)
        high &= (y == 29) | (x < 58) | (x >= 100)
        known = (y == 14) & (x >= 8) & (x < 17)
        remote = (y == 3) & (x >= 60) & (x < 98)
        z = np.where(wet, .1, np.where(side, .2, np.where(high, 1.75, -.3)))
        for visible in (False, True):
            self.verify(plane(z, wet, known | side | high | (remote & visible)), wet, .1)
