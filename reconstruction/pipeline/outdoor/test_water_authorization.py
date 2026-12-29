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
    def test_a_withdrawal_never_coexists_with_an_extension(self):
        from unittest.mock import patch
        parts = pools(30)
        parts[2]['z'] += np.arange(30)[:, None] * .05
        raw, refs = project(parts)
        ids = raw['indices'] % 17 < 6
        raw['count'][ids] = [8, 8, 0, 0, 0, 0, 8, 8, 0]
        raw['yes'][ids] = 0
        fit = review.auth.local_support

        def inconsistent(seed, candidates, *args):
            label, measured, _, records = fit(seed, candidates, *args)
            return label, measured, candidates, records

        with patch.object(review.auth, 'local_support', side_effect=inconsistent):
            with self.assertRaisesRegex(ValueError, 'conflicting withdrawal'):
                review.classify(*parts, raw, refs)

    def test_published_receipts_expire_with_the_whole_observation_contract(self):
        from unittest.mock import patch
        import coarse_reader
        import test_water_binding as binding
        import water_consensus as consensus
        from coreio import load, save, sha, X
        from observation import persist

        f = binding.BindingTests('test_collect_and_plan')
        self.addCleanup(f.doCleanups)
        f.setUp()
        proof = dict(code=sha(X/'water_review.py'))
        save(f.base/'water.json', dict(load(f.base/'water.json'), review=proof))
        save(f.root/'surface.json', proof)
        persist(f.base/'water_evidence.npz', wet=f.parts[1]['w'])
        audit = dict(sha='model', source=sha(f.root/'surface.json'), checker=sha(X/'check_water_review.py'),
                     artifacts=review.artifacts(f.base))
        save(f.root/'diagnostics/water_checked.json', audit)
        read = lambda: coarse_reader.water_receipts(f.root, 'model')
        self.assertEqual(read(), (proof, audit))
        drivers = consensus.drivers()
        self.assertTrue({'scene_pipeline/water_authorization.py', 'scene_pipeline/water_regions.py',
                         'scene_pipeline/water_ledger.py', 'water_consensus.py'} <= set(drivers))
        for name in drivers:
            new = dict(drivers, **{name:'modified'})
            with self.subTest(driver=name), patch.object(consensus, 'drivers', return_value=new):
                with self.assertRaisesRegex(ValueError, 'audit expired'):
                    read()
        (f.work/'SURFACE_REVIEW.md').write_text('modified')
        with self.assertRaisesRegex(ValueError, 'audit expired'):
            read()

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
            # The original synthetic packet has eight model cameras but
            # claims twelve views of the parent. It can no longer grant edits.
            consensus.collect('site', 'base', 'short')
            with self.assertRaisesRegex(ValueError, 'registered views'):
                review.plan(f.root, 'short', for_write=True)
            # Additional registered views can support the original height
            # even if only eight frames project onto the review footprint.
            cameras = f.names+[str(i) for i in range(8, 12)]
            save(f.root/'source.json', dict(files=[dict(name=n, role='model') for n in cameras]))
            save(f.root/'undistorted.json', dict(images={n:'registered' for n in cameras}))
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
        for field in ('identity', 'pools', 'groups'):
            edited = deepcopy(first)
            if field == 'identity':
                edited[field]['version'] = True
            elif field == 'pools':
                edited[field][0]['body'] = True
            else:
                edited[field][0]['id'] = True
            self.assertEqual(edited, first)
            save(where/'repeat/record.json', edited)
            with self.assertRaises(ValueError):
                review.plan(f.root, 'repeat', for_write=True)
        for key in ('identity', 'views'):
            corrupt = deepcopy(first)
            if key == 'identity':
                corrupt[key]['kind'] = 'elevation'
            else:
                corrupt[key][0] = corrupt[key][1]
            save(where/'repeat/record.json', corrupt)
            with self.assertRaises(ValueError):
                review.plan(f.root, 'repeat', for_write=True)
        # The planner can fail after writing arrays. A rejected transaction
        # must never be signed even when the number of changed cells is right.
        original_counts = review.counts
        for field in ('water', 'disputed'):
            wrong = original_counts(a, w)
            wrong[field] += 1
            dest = f.root.parent/('bad_'+field)
            with patch.object(review, 'input_links'), patch.object(review, 'counts',
                    side_effect=[wrong, dict(original_counts(a, w), water=144)]):
                with self.assertRaisesRegex(ValueError, 'water balance'):
                    review.run(f.root, dest, 'one')
            self.assertFalse((dest/'surface.json').exists())
            self.assertFalse((dest/'diagnostics/water_checked.json').exists())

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
        damaged = deepcopy(ledger)
        damaged['review']['authorization']['version'] = True
        save(out/'water.json', damaged)
        with self.assertRaisesRegex(ValueError, 'reopened pool records'):
            replay()
        for branch in ('version', 'origin', 'shifted'):
            edited = deepcopy(proof)
            if branch == 'version':
                edited['authorization']['version'] = True
            elif branch == 'origin':
                edited['detail'][0]['components'][0]['origin'] = True
            else:
                edited['shifted'] = False
            self.assertEqual(edited, proof)  # Plain dict comparison cannot tell the types apart.
            save(out/'water.json', dict(ledger, review=edited))
            with self.assertRaises(ValueError):
                checker.replay(f.root, out, edited, d, grid, materials)
        save(out/'water.json', ledger)
        # A second barrier now strands the only two measured columns.
        changed = solid.copy()
        changed[:, 5] = True
        np.save(f.base/'built.npy', changed)
        with self.assertRaises(ValueError):
            replay()
        self.assertFalse(review.plan(f.root, 'one', for_write=True)[0]['add'].any())


class Summary(unittest.TestCase):
    def test_height_gate_is_checked_on_each_original_component(self):
        parts, _, left, right = observation((4, 5), split=True)
        for h in (-1., -1.01, -1.19):
            parts[2]['z'][:, 4:6] = h
            delta, rows = review.classify(*parts, *project(parts))
            np.testing.assert_array_equal(delta['add'], left & (h == -1.))
            self.assertEqual(rows[0]['components'][0]['measured'], 24)
            self.assertEqual(rows[0]['components'][0]['reason'], 'supported' if h == -1. else 'height')

    def test_review_distinguishes_unresolved_from_disputed_even_without_extensions(self):
        from coreio import X
        from coarse_reader import water_summary
        row = dict(old_disputed=108, new_disputed=108, old_ambiguous=72, new_ambiguous=36,
                   returned_bed=0, added=36, former_ground=20, direct_preserved=14, shifted=0,
                   detail=[dict(add=12, minimum_directions=4), dict(add=24, minimum_directions=3)])
        report = water_summary(row)
        self.assertIn('未决格分别为 72 和 36 格', report['text'])
        self.assertIn('争议格均为 108 格', report['text'])
        self.assertIn('至少有 3 个方位', report['text'])
        row.update(old_ambiguous=0, new_ambiguous=0, returned_bed=180, added=0, former_ground=0,
                   detail=[dict(add=0, withdraw=180)])
        report = water_summary(row)
        self.assertIn('撤回 180 格', report['text'])
        self.assertNotIn('方位', report['text'])
        self.assertNotIn('新增', report['text'])
        self.assertIn("put('review',x.review ? x.review.text : '')", (X/'report/coarse.template').read_text())
        for error in ({'shifted':1}, {'new_disputed':0}, {'added':1}, {'former_ground':1},
                      {'new_ambiguous':False}, {'old_disputed':-1}):
            with self.assertRaises(ValueError):
                water_summary(dict(row, **error))


class Contacts(unittest.TestCase):
    def test_old_frontier_needs_face_contact_and_positive_votes(self):
        parts, _, _, right = observation((7, 8))
        y, x = np.indices(right.shape)
        target = (y == 4) & (x == 14)
        for condition, votes, want in (
                ('distant', x != 13, False),
                ('diagonal', target | ((y == 3) & (x == 13)), False),
                ('adjacent', target | ((y == 4) & (x == 13)), True)):
            with self.subTest(contact=condition):
                raw, refs = project(parts)
                for key in ('count', 'azimuth', 'yes'):
                    raw[key][~votes.flat[raw['indices']]] = 0
                delta, _ = review.classify(*parts, raw, refs)
                np.testing.assert_array_equal(delta['add'], target & want)
                np.testing.assert_array_equal(delta['origin'][right], (target & want)[right])

    def test_two_sources_touch_one_extension_choose_a_supported_witness(self):
        parts, _, _, right = observation(range(4, 14))
        y, x = np.indices(right.shape)
        parts[5][:] = (y == 5) & (x < 14)
        for votes, witness in ((x >= 4, 1), ((y > 5) | right, 2), ((y < 5) | right, 1)):
            raw, refs = project(parts)
            for key in ('count', 'azimuth', 'yes'):
                raw[key][~votes.flat[raw['indices']]] = 0
            delta, rows = review.classify(*parts, raw, refs)
            np.testing.assert_array_equal(delta['add'], right)
            np.testing.assert_array_equal(delta['origin'][right], witness)
            self.assertEqual([e['added'] for e in rows[0]['components']], [24*(i == witness) for i in (1, 2)])


class Densities(unittest.TestCase):
    def test_density_requires_one_integer_per_cell(self):
        parts, _, _, right = observation((7, 8))
        a, w, p, grid, road, solid = parts
        raw, refs = project(parts)
        for key in ('num', 'agree'):
            valid = grid[key]
            for value in (valid[:1], valid[:, :1], valid.astype(float), valid.astype(bool),
                          np.full_like(valid, -1), np.full_like(valid, 2**(31 if key == 'num' else 16)), None):
                trial = dict(grid)
                if value is None:
                    del trial[key]
                else:
                    trial[key] = value
                with self.assertRaisesRegex(ValueError, 'density'):
                    review.classify(a, w, p, trial, road, solid, raw, refs)
        with self.assertRaisesRegex(ValueError, 'density'):
            review.classify(a, w, p, dict(grid, cnt=grid['agree']-1), road, solid, raw, refs)
        with self.assertRaisesRegex(ValueError, 'density'):
            review.classify(a, w, p, dict(grid, cnt=np.full_like(grid['agree'], 65536)), road, solid, raw, refs)
        sparse = dict(grid, num=np.zeros_like(grid['num']), agree=np.zeros_like(grid['agree']))
        with self.assertRaisesRegex(ValueError, 'unsupported height'):
            review.classify(a, w, p, sparse, road, solid, raw, refs)
        # Point counts and agreeing depth views have separate denominators.
        for key in ('num', 'agree'):
            other = dict(grid)
            other[key] = np.zeros_like(grid[key])
            delta, _ = review.classify(a, w, p, other, road, solid, raw, refs)
            np.testing.assert_array_equal(delta['add'], right)

    def test_native_height_must_follow_the_original_observations(self):
        parts, _, _, _ = observation((7, 8))
        p, g = parts[2:4]
        z = p['z']
        a = np.stack([z, z, z])
        n = np.zeros_like(g['num'])
        for grid in (dict(g, f=a), dict(g, mid=z), dict(g, num=n, agree=n),
                     dict(g, num=n, f=a, mid=z+.01), dict(g, f=a+.01, mid=z),
                     dict(g, f=a[:, :1], mid=z), dict(g, f=a, mid=z[:1]),
                     dict(g, f=a.astype(int), mid=z), dict(g, f=a, mid=z.astype(int))):
            with self.assertRaises(ValueError):
                review.auth.check_measurements(p, grid)
        review.auth.check_measurements(p, dict(g, num=n, f=a+.01, mid=z))
        review.auth.check_measurements(p, dict(g, agree=n, f=a, mid=z+.01))
        # The compact record has no quantiles. Its support must still be possible.
        review.auth.check_measurements(p, g)
        with self.assertRaises(ValueError):
            review.auth.check_measurements(dict(p, z=np.full_like(z, np.nan)), g)

    def test_pure_fit_never_broadcasts_one_row(self):
        parts, _, _, _ = observation((7, 8))
        _, w, p, grid = parts[:4]
        rays = dict(observations=grid['num'], auxiliary=grid['agree'])
        with self.assertRaises(ValueError):
            review.characterize(w['w'] > 0, p, dict(grid, num=grid['num'][:1]), rays)

    def test_cloud_samples_do_not_count_as_registered_views(self):
        from scene_pipeline.water_authorization import check_camera_counts
        parts, _, _, _ = observation((7, 8))
        plane, grid = parts[2:4]
        g = dict(grid, num=np.full(plane['z'].shape, 1000), cnt=np.full(plane['z'].shape, 12))
        check_camera_counts(plane, g, 12)
        for key in ('cnt', 'agree'):
            bad = dict(g)
            if key == 'agree':
                del bad['cnt']
            bad[key] = bad[key].copy()
            bad[key][0, 0] = 13
            with self.assertRaisesRegex(ValueError, 'depth support'):
                check_camera_counts(plane, bad, 12)
        for counts in ([13, 1, 12, 12, 12, 0, 12, 12], [8, 1, 8, 8, 8, 0, 8, 0],
                       [8, 0, 8, 9, 0, 0, 0, 0], [8, 0, 8, 8, 7, 2, 7, 7],
                       [8, 0, 8, 8, 0, 0, 9, 0], [8, 0, 8, 8, 0, 0, 0, 9],
                       [8, 0, 8, 8, 8, 0, 4, 3]):
            v = plane['v'].copy()
            v[0, 0] = counts
            with self.assertRaises(ValueError):
                check_camera_counts(dict(plane, v=v), g, 12)

    def test_either_source_needs_two_returns_and_agreement_cannot_exceed_total(self):
        parts, _, _, _ = observation((7, 8))
        p, g = parts[2:4]
        for n, agree in ((0, 1), (1, 0), (1, 1), (2, 0), (0, 2)):
            trial = dict(g)
            trial['num'] = np.full_like(g['num'], n)
            trial['agree'] = np.full_like(g['agree'], agree)
            trial['cnt'] = trial['agree'].copy()
            if max(n, agree) < 2:
                with self.assertRaisesRegex(ValueError, 'unsupported height'):
                    review.auth.check_measurements(p, trial)
            else:
                review.auth.check_measurements(p, trial)
        cnt = g['agree'].copy()
        cnt[0, 7] = 11
        with self.assertRaisesRegex(ValueError, 'exceeds depth views'):
            review.auth.check_measurements(p, dict(g, cnt=cnt))

    def test_parent_classifications_must_be_realisable_frame_by_frame(self):
        from itertools import product
        from scene_pipeline.water_authorization import check_camera_counts
        from scene_pipeline.water_shores import review_candidate

        blank = np.zeros((1, 1), int)
        grid = dict(num=blank, agree=blank)

        def check(n, row):
            votes = np.array([[[n, 0, n, 0, *row]]], 'u2')
            check_camera_counts(dict(good=blank > 0, v=votes), grid, n)
            return bool(review_candidate(votes)[0, 0])

        # Rebuild the parent's rule from individual binary detections.
        # Unlike the W2 vote, each positive source can coexist with a clash.
        states = [(int((a or b) and not bad), bad, a, b)
                  for a, b, bad in product(range(2), repeat=3)]
        possible = {(0, 0, 0, 0)}
        for n in range(1, 5):
            possible = {tuple(x+y for x, y in zip(prev, frame))
                        for prev in possible for frame in states}
            for row in product(range(n+1), repeat=4):
                if row in possible:
                    check(n, row)
                else:
                    with self.assertRaisesRegex(ValueError, 'parent vote counts'):
                        check(n, row)

        # One impossible extra detection would authorize the next column.
        self.assertFalse(check(14, (7, 2, 9, 0)))
        self.assertTrue(check(14, (8, 2, 10, 0)))
        self.assertTrue(check(14, (7, 2, 7, 9)))
        for row in ((7, 2, 10, 0), (7, 2, 7, 10)):
            with self.assertRaises(ValueError):
                check(14, row)
        self.assertTrue(check(65534, (65532, 2, 65534, 65534)))
        with self.assertRaises(ValueError):
            check(65534, (65533, 2, 65534, 65534))

    def test_camera_bounds_require_exact_parent_shape_and_wide_arithmetic(self):
        check = review.auth.check_camera_counts
        parts, _, _, _ = observation((7, 8))
        plane, grid = parts[2:4]
        v = plane['v']
        for bad in (v[:1], v.astype(np.int32)):
            with self.assertRaises(ValueError):
                check(dict(plane, v=bad), grid, 65534)
        plane['v'][0, 0] = (65534, 0, 65534, 3, 50000, 0, 40000, 40000)
        try:
            check(plane, grid, 65534)
        except ValueError as error:
            self.fail(f'valid overlapping large counts rejected: {error}')
        plane['v'][0, 0] = (65534, 0, 65534, 3, 60000, 40000, 30000, 30000)
        with self.assertRaises(ValueError):
            check(plane, grid, 65534)
        plane['v'][0, 0] = (14464, 40000, 40000, 3, 0, 0, 0, 0)
        with self.assertRaises(ValueError):
            check(plane, grid, 65534)

    def test_unused_registered_frame_cannot_supply_parent_if_outside_model(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from coreio import save
        from observation import persist
        import water_consensus as consensus
        parts, ledger, _, _ = observation((7, 8))
        a, w, p, g = parts[:4]
        raw, _ = project(parts)
        counts = {}
        _, _, refs = consensus.footprint(p, w, audit=counts)
        views = [[str(i)] + [len(raw['count'])]*3 for i in range(8)]
        pools = consensus.pool_observations(raw['groups'], refs, raw)
        names = [str(i) for i in range(12)]
        record = dict(groups=refs, accounting=counts, pools=pools, views=views, binding={})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'map'
            source.mkdir()
            for key, data in (('water', w), ('grid', g), ('plane', p)):
                persist(source/(key+'.npz'), **data)
            save(source/'water.json', ledger)
            save(root/'undistorted.json', dict(images=names))
            save(root/'source.json', dict(files=[dict(name=n, role='model' if i < 11 else 'check')
                                                 for i, n in enumerate(names)]))
            with self.assertRaisesRegex(ValueError, 'registered camera outside model'):
                review.check_projection(root, raw, record)
            record['identity'] = consensus.vote_identity({}, views, pools,
                                                         rays=consensus.water_rays.verify(raw, views))
            save(root/'source.json', dict(files=[dict(name=n, role='model') for n in names]))
            review.check_projection(root, raw, record)

    def test_parent_detector_on_one_entry_cell_cannot_unlock_the_row(self):
        from scene_pipeline.water_pools import footprint
        parts, _, _, _ = observation((7, 8))
        _, water, plane, grid = parts[:4]
        for first, wet, expected in ((9, 7, 0), (10, 7, None), (10, 8, 13)):
            plane['v'][:, 14] = (14, 0, 14, 0, 7, 2, 9, 0)
            plane['v'][6, 14, [4, 6]] = wet, first
            if expected is None:
                with self.assertRaises(ValueError):
                    review.auth.check_camera_counts(plane, grid, 14)
            else:
                review.auth.check_camera_counts(plane, grid, 14)
                groups, _, _ = footprint(plane, water)
                self.assertEqual(np.count_nonzero(groups[:, 14:16]), expected)

    def test_registered_views_use_unique_text_names_and_fit_the_counter(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from coreio import save
        from observation import persist
        import water_consensus as consensus
        parts, ledger, _, _ = observation((7, 8))
        _, w, p, g = parts[:4]
        raw, _ = project(parts)
        counts = {}
        _, _, refs = consensus.footprint(p, w, audit=counts)
        pools = consensus.pool_observations(raw['groups'], refs, raw)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'map').mkdir()
            for key, data in (('water', w), ('grid', g), ('plane', p)):
                persist(root/'map'/(key+'.npz'), **data)
            save(root/'map/water.json', ledger)
            for n, cast in ((12, str), (12, int), (65535, str)):
                names = list(map(cast, range(n)))
                views = [[v] + [len(raw['count']) if i < 8 else 0]*3 for i, v in enumerate(names)]
                save(root/'undistorted.json', dict(images=names))
                save(root/'source.json', dict(files=[dict(name=v, role='model') for v in names]))
                proof = consensus.water_rays.verify(raw, views)
                identity = consensus.vote_identity({}, views, pools, rays=proof)
                rec = dict(groups=refs, accounting=counts, pools=pools, views=views, binding={}, identity=identity)
                if n == 12 and cast is str:
                    review.check_projection(root, raw, rec)
                else:
                    with self.assertRaisesRegex(ValueError, 'invalid observation views'):
                        review.check_projection(root, raw, rec)
