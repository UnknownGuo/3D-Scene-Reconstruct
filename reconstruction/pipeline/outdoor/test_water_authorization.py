"""A vote can classify a cell but cannot supply a missing height."""
from copy import deepcopy
import unittest

import numpy as np

from scene_pipeline.water_regions import initial_water
from test_water_pools import pools, project
from water_guard import screen
import water_review as review


def observation(columns, *, split=False, turn=0):
    y, x = np.indices((12, 20))
    seed = (x >= 4) & (x < 14)
    right = (x >= 14) & (x < 16)
    left = split & (x >= 2) & (x < 4)
    good = ~seed | np.isin(x, columns)
    z = np.zeros_like(x, 'f')
    v = np.tile(np.array([12, 0, 12, 12, 0, 0, 0, 0], 'u2'), (*x.shape, 1))
    v[seed] = [12, 0, 12, 0, 12, 0, 12, 12]
    v[seed & good, 3] = 12
    v[left | right] = [12, 0, 12, 12, 10, 2, 10, 10]
    plane = dict(z=z, good=good, grade=z.copy(), v=v, e=np.ones_like(seed))
    rot = lambda m: np.rot90(m, turn)
    plane = {k:rot(field) for k, field in plane.items()}
    w, book = screen(*initial_water(plane), plane)
    review.check_screen(w, book, plane)
    np.testing.assert_array_equal(w['w'] > 0, rot(seed))
    h = np.where(rot(seed), np.nan, plane['z'])
    a = dict(w=w['w'], level=w['level'], h=h, a=h.copy(), src=rot(~seed).astype('u1'),
             cls=rot(np.where(seed, 6, 5)), ambig=w['un'])
    grid = dict(num=12*rot(good), agree=12*rot(good), vote=np.zeros((*h.shape, 7)))
    blocked = rot((x == 9) if split else (seed & (x <= 5)))
    parts = (a, w, plane, grid, np.zeros_like(blocked), blocked)
    return parts, book, rot(left), rot(right)


def apply(parts, book, raw, delta, detail):
    a, w, p, g, road, blocked = parts
    materials = dict(direct=road, reason=road.astype('u1'))
    land, new, _ = review.update(a, w, materials, p, g, dict(scores=g['vote']), delta)
    records = review.body_records(w, book, new, delta, detail, raw['groups'])
    mask = delta['add'] | delta['retire']
    for k in ('body', 'w', 'level'):
        np.testing.assert_array_equal(new[k][~mask], w[k][~mask])
    np.testing.assert_array_equal(new['disputed'], w['disputed'])
    assert not (mask & (road | blocked)).any()
    assert (new['w'] > 0).sum() == book['cells'] + delta['add'].sum() - delta['retire'].sum()
    return land, new, records


class HeightSupport(unittest.TestCase):
    def test_protected_samples_are_not_a_height_source(self):
        for k in range(4):
            for columns, count in (((4,), 0), ((4, 5), 0), ((7, 8), 24)):
                with self.subTest(k=k, columns=columns):
                    parts, book, _, right = observation(columns, turn=k)
                    raw, refs = project(parts)
                    d, rows = review.classify(*parts, raw, refs)
                    np.testing.assert_array_equal(d['add'], right & (count == 24))
                    self.assertEqual((rows[0]['before'], rows[0]['eligible_seed']), (120, 96))
                    self.assertEqual(rows[0]['measured_seed'], count)
                    self.assertEqual(d['height_support'].sum(), count)
                    self.assertFalse(d['origin'][parts[5]].any())
                    self.assertFalse(d['retire'].any() or d['adjust'].any())
                    self.assertEqual(rows[0]['add'], count)
                    apply(parts, book, raw, d, rows)

    def test_one_pool_two_components_require_two_fits(self):
        for columns, expect in (((4, 5), 'left'), ((11, 12), 'right'), ((5, 11), ''),
                                ((4, 5, 10, 11), 'both')):
            for road in (False, True):
                with self.subTest(side=expect, road=road):
                    parts, book, left, right = observation(columns, split=True)
                    if road:
                        parts = (*parts[:4], parts[5], parts[4])
                    raw, refs = project(parts)
                    d, rows = review.classify(*parts, raw, refs)
                    want = (left & (expect in ('both', 'left'))) | (right & (expect in ('both', 'right')))
                    np.testing.assert_array_equal(d['add'], want)
                    self.assertEqual(len(rows[0]['components']), 2)
                    for accepted in (want & left, want & right):
                        if accepted.any():
                            source, = np.unique(d['origin'][accepted])
                            self.assertGreater(source, 0)
                            measured = (d['origin'] == source) & d['height_support']
                            self.assertEqual(measured.sum(), 24)
                            self.assertEqual(accepted.nonzero()[1].mean() > 9, measured.nonzero()[1].mean() > 9)
                    apply(parts, book, raw, d, rows)

    def test_frontier_vote_and_old_measured_surface_are_independent(self):
        parts, book, left, right = observation((6, 7), split=True)
        raw, refs = project(parts)
        for k in ('count', 'azimuth', 'yes'):
            raw[k][(raw['indices'] % 20 >= 5)] = 0
        d, rows = review.classify(*parts, raw, refs)
        np.testing.assert_array_equal(d['add'], left)
        self.assertEqual(rows[0]['observed_seed'], 12)
        self.assertEqual(rows[0]['measured_seed'], 24)
        for key in ('count', 'azimuth', 'yes'):
            raw[key][raw['indices'] % 20 == 4] = 0
        d, rows = review.classify(*parts, raw, refs)
        self.assertFalse(d['add'].any())
        self.assertEqual(rows[0]['observed_seed'], 0)
        self.assertFalse((d['origin'][left | right] > 0).any())

    def test_spatially_unequal_gradients_cannot_cancel_across_a_cut(self):
        parts, book, left, right = observation(range(4, 14), split=True)
        p = parts[2]
        y, x = np.indices(left.shape)
        for sloping in ('left', 'right', 'both'):
            wet = parts[1]['w'] > 0
            slope = wet & (x != 9) & ((sloping == 'both') | ((x < 9) == (sloping == 'left')))
            p['z'][:] = np.where(slope, (.075*(y-5.5))*np.sign(x-9), 0.)
            raw, refs = project(parts)
            d, rows = review.classify(*parts, raw, refs)
            want = (left & (sloping == 'right')) | (right & (sloping == 'left'))
            np.testing.assert_array_equal(d['add'], want)
            self.assertFalse(d['retire'].any())

    def test_a_single_legal_contact_is_sufficient_but_23_readings_are_not(self):
        parts, _, left, right = observation((4, 5), split=True)
        p = parts[2]
        parts[5][0, 9] = False
        raw, refs = project(parts)
        d, _ = review.classify(*parts, raw, refs)
        np.testing.assert_array_equal(d['add'], left | right)
        p['good'][8, 4] = False
        d, _ = review.classify(*parts, raw, refs)
        self.assertFalse(d['add'].any())
        p['good'][8, 4] = True
        p['z'][8, 4] = np.nan
        d, _ = review.classify(*parts, raw, refs)
        self.assertFalse(d['add'].any())

    def test_incompatible_heights_cannot_supply_the_last_measurements(self):
        parts, _, left, right = observation((4, 5, 6), split=True)
        for h in (.48, -1.21, np.nan, np.inf):
            parts[2]['z'][:, 4:6] = h
            d, rows = review.classify(*parts, *project(parts))
            self.assertFalse(d['add'].any())
            self.assertEqual(rows[0]['measured_seed'], 12)
            self.assertFalse(d['height_support'][:, 4:6].any())

    def test_withdrawal_is_all_or_nothing_even_when_part_of_the_bed_is_protected(self):
        parts = pools(30)
        parts[2]['z'] += np.arange(30)[:, None] * .05
        raw, refs = project(parts)
        ids = raw['indices'] % 17 < 6
        raw['count'][ids] = [8, 8, 0, 0, 0, 0, 8, 8, 0]
        raw['yes'][ids] = 0
        for status in ('road', 'tree', 'one missing', 'complete'):
            with self.subTest(status=status):
                arrays = deepcopy(parts)
                arrays[4][20, 2] = status == 'road'
                arrays[5][20, 2] = status == 'tree'
                arrays[2]['good'][20, 2] = status != 'one missing'
                d, rows = review.classify(*arrays, raw, refs)
                np.testing.assert_array_equal(d['retire'], (parts[1]['body'] == 1) & (status == 'complete'))
                self.assertEqual(rows[0]['withdraw'], 180 if status == 'complete' else 0)
                self.assertFalse(d['add'][:, :6].any())


class Lineage(unittest.TestCase):
    def test_vote_identity_is_order_independent_but_binds_each_parent_and_frame(self):
        from water_consensus import vote_identity
        binding = {'map/water.npz':'a', 'map/water.json':'b'}
        views = [['x', 10, 9, 7], ['y', 10, 9, 5]]
        masks = [dict(body=1, digest='first'), dict(body=2, digest='second')]
        identity = vote_identity(binding, views, masks)
        self.assertEqual(identity, vote_identity(binding, views[::-1], masks[::-1]))
        self.assertNotEqual(identity, vote_identity({}, views, masks))
        self.assertNotEqual(identity, vote_identity(binding, [views[0], ['z', 10, 9, 5]], masks))
        self.assertNotEqual(identity, vote_identity(binding, views, [masks[0], dict(body=2, digest='other')]))

    def test_same_parent_can_use_two_fronts_without_losing_the_trace(self):
        parts = pools(stable=(True, True))
        a, w, p, g, road, _ = parts
        old = dict(bodies=[dict(id=i, cells=36, level=(i-1)*.5, source='inferred') for i in (1, 2)])
        raw, refs = project(parts)
        for order in (1, -1):
            refs['groups'] = refs['groups'][::order]
            d, rows = review.classify(*parts, raw, refs)
            _, next_water, _ = review.update(a, w, dict(direct=road, reason=road.astype('u1')),
                                             p, g, dict(scores=g['vote']), d)
            records = review.body_records(w, old, next_water, d, rows[::order], raw['groups'])
            self.assertEqual([b['id'] for b in records], [1, 2, 3, 4])
            self.assertEqual([b['parent_body'] for b in records[2:]], [1, 2])
            self.assertEqual([b['witness_group'] for b in records[2:]], [1, 2])
            np.testing.assert_array_equal(next_water['body'][:, 6:8], 3)
            np.testing.assert_array_equal(next_water['body'][:, 9:11], 4)
            np.testing.assert_array_equal(next_water['body'][w['w'] > 0], w['body'][w['w'] > 0])
            np.testing.assert_array_equal(d['authorized'][d['add']], d['groups'][d['add']])
            self.assertEqual([r['body'] for r in rows], [1, 2])

    def test_adjustment_cannot_be_issued_or_replayed_even_at_the_matching_level(self):
        import check_water_review as checker
        parts, _, _, _ = observation((7, 8))
        a, w, p, g, road, _ = parts
        d, _ = review.classify(*parts, *project(parts))
        d['adjust'][2, 8] = True
        self.assertEqual(d['plane'][2, 8], w['level'][2, 8])
        with self.assertRaises(ValueError):
            review.update(a, w, dict(direct=road, reason=road.astype('u1')), p, g, dict(scores=g['vote']), d)
        with self.assertRaisesRegex(ValueError, 'adjustment disabled'):
            checker.replay(None, None, {}, d, None, None)

    def test_joint_authorization_must_be_reproducible_on_disk(self):
        from unittest.mock import patch
        import shutil
        import test_water_binding as binding
        import check_water_review as checker
        import water_consensus as consensus
        from coreio import load, save, sha, X
        from observation import arrays, persist

        f = binding.BindingTests('test_collect_and_plan')
        self.addCleanup(f.doCleanups)
        f.setUp()
        parts, book, left, right = observation((4, 5), split=True)
        a, w, p, g, road, solid = parts
        for dest in (f.base, f.source):
            for name, data in (('water', w), ('plane', p), ('grid', g)):
                persist(dest/(name+'.npz'), **data)
            save(dest/'water.json', book)
        (f.work/'scene_pipeline').mkdir()
        shutil.copyfile(X/'scene_pipeline/water_ledger.py', f.work/'scene_pipeline/water_ledger.py')
        persist(f.base/'land.npz', **a)
        persist(f.base/'semantic_votes.npz', scores=g['vote'])
        persist(f.base/'materials.npz', direct=road, reason=road.astype('u1'))
        persist(f.base/'solids.npz')
        (f.base/'Scene.blend').write_bytes(b'synthetic coarse parent')
        np.save(f.base/'built.npy', solid)
        save(f.base/'coarse.json', dict(inventory=sha(f.base/'inventory.json'), mesh_sha=sha(f.base/'solids.npz')))
        raw, _ = project(parts)
        readings = {k:v for k, v in raw.items() if k not in ('groups', 'level')}
        size = int((raw['groups'] > 0).sum())
        frames = [[n, size, size, size] for n in f.names]
        drivers = consensus.drivers()
        with patch.object(consensus, 'X', f.work), patch.object(consensus, 'drivers', return_value=drivers), \
                patch.object(consensus, 'Scene'), patch.object(consensus, 'projected', return_value=(readings, frames)):
            for tag in ('one', 'repeat'):
                consensus.collect('site', 'base', tag)
        where = f.work/'checks/site'
        first = load(where/'one/record.json')
        self.assertEqual(first['identity'], load(where/'repeat/record.json')['identity'])
        delta, items, *_ = review.plan(f.root, 'one', for_write=True)
        repeated, again, *_ = review.plan(f.root, 'repeat', for_write=True)
        self.assertEqual(items, again)
        review.require_same(delta, repeated, 'second projection')
        self.assertEqual(items[0]['vote_set'], first['identity']['digest'])
        self.assertEqual(items[0]['observation'], first['pools'][0]['digest'])
        np.testing.assert_array_equal(delta['add'], left)
        for key in ('identity', 'views'):
            corrupt = deepcopy(first)
            if key == 'identity':
                corrupt[key]['kind'] = 'elevation'
            else:
                corrupt[key][0] = corrupt[key][1]
            save(where/'repeat/record.json', corrupt)
            with self.assertRaises(ValueError):
                review.plan(f.root, 'repeat', for_write=True)
        child = f.root.parent/'child'
        with patch.object(review, 'input_links'):
            review.run(f.root, child, 'one')
        out = child/'assembly'
        proof = load(child/'surface.json')
        self.assertEqual(proof['authorization']['partition'], book['partition'])
        self.assertEqual(proof['new_water'], 144)
        grid, materials = (arrays(out/(k+'.npz')) for k in ('land', 'materials'))
        d = arrays(out/'water_evidence.npz')
        replay = lambda: checker.replay(f.root, out, proof, d, grid, materials)
        replay()
        for key in ('origin', 'height_support', 'decision', 'solid', 'authorized', 'groups'):
            with self.subTest(field=key):
                original = d[key]
                d[key] = np.roll(original, 1, axis=1)
                with self.assertRaises(ValueError):
                    replay()
                d[key] = original
        ledger = load(out/'water.json')
        for key in ('old_disputed', 'new_ambiguous', 'authorization', 'added'):
            before = proof[key]
            proof[key] = {} if isinstance(before, dict) else before+1
            save(out/'water.json', dict(ledger, review=proof))
            with self.assertRaises(ValueError):
                replay()
            proof[key] = before
        save(out/'water.json', ledger)
        # A second barrier now strands the only two measured columns.
        changed = solid.copy()
        changed[:, 5] = True
        np.save(f.base/'built.npy', changed)
        with self.assertRaises(ValueError):
            replay()
        self.assertFalse(review.plan(f.root, 'one', for_write=True)[0]['add'].any())
