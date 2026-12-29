"""Separate basins from projection through reread. No external cameras or field data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from coreio import load, save, sha
from observation import arrays, persist
import check_water_review as checker
from water_consensus import footprint
import water_review as review


def pools(rows=6, stable=(False, False), split=True):
    shape = (rows, 17)
    y, x = np.indices(shape)
    left, right = x < 6, x > 10
    wet = left | right
    level = np.where(left, 0., np.where(right, .5, np.nan)).astype('f')
    code = np.where(left, 2 if stable[0] else 4, right * (2 if stable[1] else 4)).astype('u1')
    dry = np.zeros(shape, bool)
    w = dict(w=code, level=level, body=left.astype('i') + 2 * right.astype('i'), un=dry.copy())
    high = np.where((x == 8) & split, 4., .25).astype('f')
    votes = np.tile([8, 0, 8, 8, 8, 0, 8, 8], (*shape, 1)).astype('u2')
    p = dict(z=high, v=votes, good=~dry, e=~dry, grade=high * 0)
    h = np.where(wet, np.nan, high)
    a = dict(w=code, level=level, h=h, a=h, src=(~wet).astype('u1'), ambig=dry.copy(),
             cls=np.where(wet, 6, 2))
    g = dict(num=x*0+12, agree=x*0+12, vote=np.zeros((*shape, 7), 'f'))
    return a, w, p, g, dry.copy(), dry.copy()


def project(parts, side=False):
    a, w, p, g, road, blocked = parts
    groups, z, refs = footprint(p, w)
    ids = np.flatnonzero(groups)
    yes = np.tile([2, 2, 2, 2, 0, 0, 0, 0], (ids.size, 1))
    counts = np.tile([8, 8, 8, 8, 8, 0, 0, 8, 0], (ids.size, 1))
    if side:
        no = ids % groups.shape[1] >= 8
        counts[no] = 0
        yes[no] = 0
    return dict(groups=groups, level=z, indices=ids, count=counts, azimuth=yes.copy(),
                yes=yes), dict(groups=refs)


class PoolTests(unittest.TestCase):
    def test_both_pools_in_projection(self):
        for kinds in [(True, True), (False, False), (False, True)]:
            with self.subTest(kinds=kinds):
                parts = pools(5, kinds, split=False)
                w, p = parts[1:3]
                # Only one contested link, not sufficient to erase either prior.
                w['w'][:, 5] = w['w'][:, 11] = 0
                w['body'][:, 5] = w['body'][:, 11] = 0
                w['level'][:, 5] = w['level'][:, 11] = np.nan
                w = {k: v[:, np.r_[0:6, 12:17]] for k, v in w.items()}
                p = {k: v[:, np.r_[0:6, 12:17]] for k, v in p.items()}
                p['v'][:, 5] = 0
                p['v'][2, 5] = p['v'][2, 4]
                groups, level, refs = footprint(p, w)
                self.assertEqual([r['seed'] for r in refs], [25, 25])
                np.testing.assert_array_equal(groups > 0, w['w'] > 0)
                np.testing.assert_array_equal(level, w['level'])

    def test_blocked_seed_is_not_an_origin(self):
        for width in [8, 9]:
            x = np.indices((3, width + 3))[1]
            for k in range(4):
                a = np.rot90(x, k)
                old = a < width
                self.assertEqual(review.grow(old, a >= 0, a >= 0, a == width-1).sum(), 0)
                self.assertEqual(review.grow(old, a >= 0, a >= 0, a < 0).sum(), 9)

    def test_explicit_barrier_and_dispute(self):
        for key in ('barrier', 'disputed'):
            parts = pools(split=False)
            parts[1][key] = np.indices((6, 17))[1] == 8
            raw, proof = project(parts)
            self.assertFalse(raw['groups'][:, 8].any())
            delta, rows = review.classify(*parts, raw, proof)
            self.assertEqual([i['add'] for i in rows], [12, 12])
            self.assertFalse(delta['adjust'].any())

    def test_projection_must_name_one_owner(self):
        parts = pools()
        raw, report = project(parts)
        raw['groups'][raw['groups'] > 0] = 1
        raw['level'][raw['groups'] > 0] = 0.
        report['groups'] = [dict(id=1, initial=[1], stable=0, seed=72, level=0.)]
        with self.assertRaises(ValueError):
            review.classify(*parts, raw, report)

    def test_empty_votes_cannot_retire(self):
        parts = pools(30)
        parts[2]['z'] += np.arange(30)[:, None] * .05
        raw, report = project(parts)
        for name in ('yes', 'count', 'azimuth'):
            raw[name][:] = 0
        delta, _ = review.classify(*parts, raw, report)
        self.assertFalse(delta['retire'].any())

    def test_missing_and_repeated_group(self):
        parts = pools()
        raw, proof = project(parts)
        for rows in ([], 2 * proof['groups']):
            with self.assertRaises(ValueError):
                review.classify(*parts, raw, dict(groups=rows))

    def test_reread_adjustment(self):
        plane = np.full((1, 1), 4., 'f')
        for key in ('add', 'adjust'):
            for value in (4., 99., np.nan, np.inf, -np.inf):
                with self.subTest(key=key, value=value):
                    flags = {k: np.full_like(plane, k == key, bool) for k in ('add', 'adjust')}
                    def check():
                        checker.check_levels(np.full_like(plane, value), dict(plane=plane, **flags))
                    if value == 4.:
                        check()
                    else:
                        with self.assertRaises(ValueError):
                            check()

    def roundtrip(self, rows, one_side, locked=False, bridge=True):
        parts = pools(rows, (locked, False))
        a, w, p, g, road, blocked = parts
        if not bridge:
            p['v'][:, 8] = 0
        raw, proof = project(parts, one_side)
        with TemporaryDirectory() as tmp:
            root, dest = (Path(tmp)/n for n in ('parent', 'child'))
            out = root/'assembly'
            out.mkdir(parents=True)
            for name, data in dict(land=a, water=w, grid=g, plane=p, solids={},
                                   materials=dict(direct=road, reason=road.astype('u1')),
                                   semantic_votes=dict(scores=g['vote'])).items():
                persist(out/(name+'.npz'), **data)
            save(out/'inventory.json', [])
            np.save(out/'built.npy', blocked)
            bodies = [dict(id=i, cells=rows*6, level=(i-1)*.5,
                           source='inferred' if locked and i == 1 else 'temporary') for i in (1, 2)]
            save(out/'water.json', dict(bodies=bodies, cells=rows*12, rejected=[]))
            save(out/'coarse.json', dict(inventory=sha(out/'inventory.json'), mesh_sha=sha(out/'solids.npz')))
            (out/'Scene.blend').write_bytes(b'fixture')
            with patch.object(review, 'provenance', return_value=(raw, proof, 'record')), \
                    patch.object(review, 'input_links'):
                review.run(root, dest, 'paired')
            out = dest/'assembly'
            new = arrays(out/'water.npz')
            delta = arrays(out/'water_evidence.npz')
            doc = load(out/'water.json')
            review.check_body_ledger(new, doc['bodies'], doc['cells'], 'reopen')
            self.assertEqual(delta['add'].sum(), rows * (2 if one_side else 4))
            self.assertFalse(delta['adjust'].any())
            self.assertTrue((new['body'][:, :6] == 1).all())
            self.assertTrue((new['body'][:, 6:8] == (3 if locked else 1)).all())
            self.assertTrue((new['body'][:, (11 if one_side else 9):] == 2).all())
            self.assertFalse(new['body'][:, 8:(11 if one_side else 9)].any())
            self.assertTrue((new['level'][:, :8] == 0.).all())
            self.assertTrue((new['level'][:, (11 if one_side else 9):] == .5).all())
            self.assertEqual(len(doc['bodies']), 2 + int(locked))
            if locked:
                self.assertEqual(doc['bodies'][-1]['parent_body'], 1)
            self.assertEqual(len(doc['review']['detail']), 2)
            self.assertEqual(doc['review']['detail'][1]['observed'], 0 if one_side else rows*8)

    def test_write_two_independent_levels(self):
        self.roundtrip(4, False)

    def test_write_only_one_side(self):
        for bridge in (False, True):
            with self.subTest(bridge=bridge):
                self.roundtrip(6, True, bridge=bridge)

    def test_stable_never_promotes_growth(self):
        self.roundtrip(6, False, locked=True)


class EvidenceTests(unittest.TestCase):
    def test_late_separator_can_resolve_but_not_invent_ownership(self):
        for i in (4, 5, None):
            for k in range(4):
                with self.subTest(protected=i, turn=k):
                    parts = pools(split=False)
                    if i is not None:
                        parts[i][:, 8] = True
                    parts = tuple({name: np.rot90(v, k) for name, v in d.items()}
                                  if isinstance(d, dict) else np.rot90(d, k) for d in parts)
                    delta, rows = review.classify(*parts, *project(parts))
                    self.assertEqual(delta['add'].sum(), 24 if i is not None else 0)
                    self.assertFalse(np.rot90(delta['add'], -k)[:, 8].any())
                    self.assertFalse(delta['adjust'].any())

    def test_sloping_dry_bed_needs_explicit_votes_on_entire_pool(self):
        parts = pools(30)
        parts[2]['z'] += np.arange(30)[:, None] * .05
        raw, proof = project(parts)
        ids = raw['indices'] % 17 < 6
        raw['count'][ids] = [8, 8, 0, 0, 0, 0, 8, 8, 0]
        raw['yes'][ids] = 0
        for observed in (True, False):
            if not observed:
                raw['count'][0] = 0
                raw['azimuth'][0] = 0
            delta, _ = review.classify(*parts, raw, proof)
            np.testing.assert_array_equal(delta['retire'], (parts[1]['body'] == 1) & observed)

    def test_vote_free_seeds_cannot_authorize_an_extension(self):
        parts = pools()
        raw, proof = project(parts)
        for key in ('count', 'azimuth', 'yes'):
            raw[key][parts[1]['w'].flat[raw['indices']] > 0] = 0
        delta, _ = review.classify(*parts, raw, proof)
        self.assertFalse(delta['add'].any())

    def test_proposal_accounting_includes_unqualified_priors(self):
        parts = pools(3)
        audit = {}
        _, _, refs = footprint(parts[2], parts[1], audit=audit)
        self.assertEqual(refs, [])
        self.assertEqual(audit['prior'], sum(r['cells'] for r in audit['skipped']))
        self.assertEqual(audit['candidates'], sum(audit[k] for k in
                         ('proposed', 'unassigned', 'vetoed', 'contested')))

    def test_withdraw_whole_temporary_body_ledger(self):
        parts = pools()
        w = parts[1]
        child = {key:v.copy() for key,v in w.items()}
        retire = w['body']==1
        for key,value in [('w',0),('body',0),('level',np.nan)]:
            child[key][retire] = value
        changes = dict(retire=retire)
        rows = [dict(id=i, source='temporary', cells=36, level=.5*(i-1)) for i in (1,2)]
        result = review.body_records(w,dict(bodies=rows),child,changes,[],w['body'])
        self.assertEqual(result,rows[1:])
        changes['retire'][0,0] = False
        with self.assertRaises(ValueError):
            review.body_records(w,dict(bodies=rows),child,changes,[],w['body'])

    def test_fully_excluded_third_pool_cannot_resolve_a_tie(self):
        _,w,p,*_ = pools(split=False)
        for d in (w,p):
            for key,array in d.items():
                d[key] = np.concatenate((array,array[:,:6]),axis=1)
        w['body'][:,-6:] = 3
        p['e'][:,-6:] = False
        groups,_,refs = footprint(p,w)
        self.assertEqual(len(refs),3)
        self.assertFalse(groups[:,8].any())
        self.assertEqual(refs[2]['support'],36)
        self.assertEqual([r['support'] for r in refs],[48,48,36])

    def test_reject_relocated_disputes_and_stale_observed_interior(self):
        from test_water_regions import initial, plane
        from water_guard import screen
        p = plane(np.full((6,14),2.))
        p['v'][:,13] = 0
        p['v'][:,7:13,7] = 0
        p['v'][:,6] = [12,0,12,12,10,2,10,10]
        w,record = initial(p)
        water,ledger = screen(w,record,p)
        review.check_screen(water,ledger,p)
        moved = dict(water,disputed=np.roll(water['disputed'],1,axis=1))
        with self.assertRaises(ValueError):
            review.check_screen(moved,ledger,p)
        p['v'][:,:6,4:6] = [0,8]
        with self.assertRaises(ValueError):
            review.check_screen(water,ledger,p)

    def test_unreachable_pool_cannot_steal_an_observation_slot(self):
        from test_water_regions import initial, plane
        from water_guard import screen
        y,x = np.indices((13,25))
        seed = (y < 6) & ((x < 6) | (x >= 19))
        for third in (False,True):
            p = plane(np.full(x.shape,2.), seed | (third & (y>=7) & (x>=9) & (x<15)))
            p['v'][(y<6) & ~seed] = [12,0,12,12,10,2,10,10]
            for k in range(4):
                with self.subTest(third=third, rotation=k):
                    q = {n:np.rot90(v,k) for n,v in p.items()}
                    w,doc = initial(q)
                    w,doc = screen(w,doc,q)
                    review.check_screen(w,doc,q)
                    a = dict(w=w['w'],level=w['level'],src=(w['w']==0).astype('u1'),ambig=w['un'])
                    road = np.rot90((x==12)&(y<6),k)
                    grid = dict(num=road*0+12,agree=road*0+12)
                    parts = a,w,q,grid,road,road&False
                    raw,proof = project(parts)
                    delta,rows = review.classify(*parts,raw,proof)
                    self.assertEqual(sorted(row['add'] for row in rows), [0,36,36] if third else [36,36])
                    expected = np.rot90((y<6)&~seed&(x!=12),k)
                    np.testing.assert_array_equal(delta['add'], expected)

    def test_replay_checks_inherited_observation_fields(self):
        from test_water_regions import initial, plane
        from water_guard import screen
        p = plane(np.full((12,12),2.))
        w,ledger = screen(*initial(p),p)
        review.check_screen(w,ledger,p)
        for field,bad in [('inside_support',1000000),('coincident',9999),
                          ('shore',dict(banks=2,pairs=1)),('sectors',[2.]*4)]:
            with self.subTest(field=field):
                record = dict(ledger['bodies'][0],**{field:bad})
                with self.assertRaises(ValueError):
                    review.check_screen(w,dict(ledger,bodies=[record]),p)
