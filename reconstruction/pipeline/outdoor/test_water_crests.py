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

    def test_measured_height_changes_along_a_dam(self):
        y, x = np.indices((25, 25))
        no = np.zeros_like(x, bool)
        for left in (12, y):
            a, b = x < left, x > left
            dam = ~(a | b)
            for row in (0, 12, 24):
                hit = dam & (y == row)
                for h in (3.4, 3.52, 4.48, 4.6):
                    for voted in (a | b | hit, None):
                        with self.subTest(a=int(a[0].sum()), row=row, height=h, full=voted is None):
                            z = np.where(dam, 4., 1.75*b)
                            z[hit] = h
                            self.check_grids(plane(z, voted), a+2*b, [0., 1.75], no)
                opening = plane(4.*(dam & ~hit))
                self.check_grids(opening, (~dam | hit).astype(int), [0.], no)

    def test_broad_ridge_with_variable_crest(self):
        y, x = np.indices((25, 25))
        high = np.random.default_rng(420).uniform(3.3, 4.7, x.shape)
        for left in (12, 9+y//4, y):
            a, b = x < left, x >= left+3
            for z in (4.+.8*(y % 2), high):
                with self.subTest(a=int(a[0].sum()), max=z.max()):
                    data = np.where(a | b, 1.75*b, z)
                    self.check_grids(plane(data), a+2*b, [0., 1.75], np.zeros_like(a))

    def test_raster_phase_when_measured_flanks_contradict_line(self):
        y, x = np.indices((25, 25))
        for left, width, row in ((((y-12)*7)//9+18, 3, 17),
                                 (((y-12)*13+9)//14+19, 5, 17),
                                 (((y-12)*11+10)//12+17, 4, 19)):
            a, b = x < left, x >= left+width
            dam = ~(a | b)
            for part in (dam, (x == left-1) | (x == left+width)):
                gap = part & (y == row)
                for k in range(4):
                    with self.subTest(k=k, row=row, width=width, n=gap.sum()):
                        z = np.where(dam, 4., .3*b)
                        z[gap] = np.nan
                        p = plane(np.rot90(z, k), good=np.rot90(~gap, k))
                        self.check_grids(p, np.rot90(a+2*b, k), [0., .3], np.rot90(dam & gap, k))

    def test_two_high_shoulders_and_unrelated_dropouts(self):
        y, x = np.indices((25, 25))
        for left in (12, 6+y//2, y):
            for width in (1, 3):
                a, b = x < left, x >= left+width
                dam = ~(a | b)
                hit = dam & (y == 12)
                for state in ('dry', 'missing', 'remote', 'open', 'alternating'):
                    h = 0. if state == 'open' else 1.75 if state == 'remote' else .30
                    high = 4. + .6*(abs(y-12) == 1)
                    gap = np.zeros_like(dam)
                    if state == 'remote':
                        high = 4. + .6*(y == 12)
                        gap = (y == 12) & ((x == 6) | (x == 9))
                    if state in ('missing', 'alternating'):
                        gap = hit
                    if state == 'alternating':
                        high = 4. + .8*(y % 2)
                    data = np.where(dam, high, h*b)
                    truth = a + 2*b
                    if state == 'open':
                        data[hit] = 0.
                        truth = (~dam | hit).astype(int)
                    data[gap] = np.nan
                    for vote in (a | b | hit, None):
                        with self.subTest(state=state, width=width, n=a.sum(), all=vote is None):
                            self.check_grids(plane(data, vote, ~gap), truth, [0.] if state == 'open'
                                             else [0., h], gap & dam)

    def test_w2_gap_between_elevated_sections(self):
        import water_review as review
        from test_water_pools import project
        y, x = np.indices((25, 25))
        a, b = x < 12, x > 12
        gap = (x == 12) & (y == 12)
        no = np.zeros_like(a)
        for state in ('bump', 'dip', 'alternating', 'low'):
            with self.subTest(state=state):
                h = 0. if state == 'low' else .3
                crest = 4.+(-.6 if state == 'dip' else .6)*(abs(y-12) == 1)
                if state == 'alternating':
                    crest = 4.+.8*(y % 2)
                z = np.where(a | b, h*b, crest)
                z[gap] = 0. if state == 'low' else np.nan
                p = plane(z, a, np.isfinite(z))
                p['v'][gap | b] = [12, 0, 12, 12, 8, 2, 8, 8]
                w, log = screen(*initial(p), p)
                check_screen(w, log, p)
                land = np.where(a, np.nan, 0.).astype('f')
                mesh = dict(w=w['w'], level=w['level'], ambig=w['un'], src=(~a).astype('u1'),
                            h=land, a=land, cls=a*6)
                votes = np.zeros(a.shape+(7,), 'f')
                grid = dict(num=12+no, agree=12+no, vote=votes)
                ctx = mesh, w, p, grid, no, no
                raw, refs = project(ctx)
                added = gap | b if state == 'low' else no
                np.testing.assert_array_equal(raw['groups'] > 0, a | added)
                delta, items = review.classify(*ctx, raw, refs)
                np.testing.assert_array_equal(delta['add'], added)
                _, child, _ = review.update(mesh, w, dict(direct=no, reason=no.astype('u1')),
                                            p, grid, dict(scores=votes), delta)
                ledger = review.body_records(w, log, child, delta, items, raw['groups'])
                np.testing.assert_array_equal(child['body'], (a | added).astype(int))
                np.testing.assert_array_equal(child['level'][a | added], 0.)
                self.assertEqual(ledger[0]['cells'], int((a | added).sum()))

    def test_missing_water_shoulders_do_not_widen_a_slanted_crest(self):
        y, x = np.indices((25, 25))
        rng = np.random.default_rng(404)
        for width in (1, 3):
            a, b = x < y, x >= y+width
            dam = ~(a | b)
            gaps = (np.random.default_rng(404).random(x.shape) < .4) & ~dam
            for high in (4.+.6*(abs(y-12) == 1), rng.uniform(3.3, 4.7, x.shape)):
                for missing in ((dam & (y == 12)), dam & (y == 24), dam & (y == 0)):
                    z = np.where(dam, high, 1.75*b)
                    z[gaps | missing] = np.nan
                    self.check_grids(plane(z, good=np.isfinite(z)), a+2*b, [0., 1.75], missing)

    def test_wide_plateau_or_narrow_middle_pool(self):
        for width, centre, h in ((4, 2, .3), (1, 3, 1.75), (7, 1, 3.), (12, 0, 1.75)):
            size = 12 if width != 1 else 10
            y, x = np.indices((25, 2*size+centre+(2 if centre else 1)*width))
            a = x < size
            b = (x >= size+width) & (x < size+width+centre)
            c = x >= x.shape[1]-size
            wet = a | b | c
            z = np.where(wet, b*h+c*(1.75 if width != 1 else 0.), 4.)
            claim = a+2*b+3*c if centre else a+2*c
            levels = [0., h, 1.75 if width != 1 else 0.] if centre else [0., h]
            hit = y == 12
            for vote in (wet, wet | (hit & (x == size)), wet | hit, None):
                with self.subTest(width=width, centre=centre, n=vote.sum() if vote is not None else 0):
                    self.check_grids(plane(z, vote), claim, levels, np.zeros_like(wet))
            self.check_grids(plane(4.*~(wet | hit)), (wet | hit).astype(int), [0.], np.zeros_like(wet))

    def test_independent_ends_of_a_bent_crest(self):
        import water_review as review
        from test_water_pools import project
        for mirror in (1, -1):
            for turn in range(4):
                y, x = np.rot90(np.indices((25, 25))[:, :, ::mirror], turn, axes=(1, 2))
                left = 12 + np.clip(y-3, 0, 3)
                a, b = x < left, x > left
                gap = (x == left) & (y == 19)
                z = np.where(x == left, 4.+.6*(abs(y-19) == 1), .3*b)
                z[gap] = np.nan
                with self.subTest(mirror=mirror, turn=turn):
                    self.check_grids(plane(z, a | b | gap, ~gap), a+2*b, [0., .3], gap)
                    p = plane(z, a, ~gap)
                    p['v'][b | gap] = [12, 0, 12, 12, 8, 2, 8, 8]
                    w, rec = screen(*initial(p), p)
                    land = np.where(a, np.nan, 0.).astype('f')
                    mesh = dict(w=w['w'], level=w['level'], ambig=w['un'], src=(~a).astype('u1'),
                                h=land, a=land, cls=a*6)
                    no = np.zeros_like(a)
                    votes = np.zeros(a.shape+(7,), 'f')
                    grid = dict(num=12+no, agree=12+no, vote=votes)
                    ctx = mesh, w, p, grid, no, no
                    raw, refs = project(ctx)
                    np.testing.assert_array_equal(raw['groups'] > 0, a)
                    delta, items = review.classify(*ctx, raw, refs)
                    self.assertFalse(delta['add'].any())
                    _, child, _ = review.update(mesh, w, dict(direct=no, reason=no.astype('u1')),
                                                p, grid, dict(scores=votes), delta)
                    ledger = review.body_records(w, rec, child, delta, items, raw['groups'])
                    self.assertEqual(ledger[0]['cells'], 360)
                    np.testing.assert_array_equal(child['body'], a.astype(int))

    def test_disconnected_trough_fragments_do_not_disable_both_dams(self):
        y, x = np.indices((25, 51))
        start = 12+y//2
        a, c = x < start, x >= start+15
        b = x == start+7
        z = np.where(a | c, 0., np.where(b, .3, 4.))
        p = plane(z, a | b | c | (y == 12))
        self.check_grids(p, a+2*c, [0., 0.], np.zeros_like(b))

    def test_short_scans_and_single_missing_strip(self):
        for width in (1, 2):
            y, x = np.indices((32, width))
            valid = (x != 0) | (y != 4)
            p = plane(0.*x, good=valid)
            self.check_grids(p, np.ones_like(x), [0.], np.zeros_like(valid))
        y, x = np.indices((6, 36))
        a, b = x < 12, x >= 24
        gap = ~(a | b) & (y == 3)
        z = np.where(a | b, 1.75*b, 4.+.8*(y % 2))
        self.check_grids(plane(z, good=~gap), a+2*b, [0., 1.75], gap)

    def test_small_but_viable_high_pool_inside_ring_dam(self):
        from scipy import ndimage as nd
        y, x = np.indices((25, 25))
        for rows, cols in ((4, 6), (5, 5), (6, 6), (6, 7)):
            inside = (x >= 10) & (x < 10+cols) & (y >= 10) & (y < 10+rows)
            dam = nd.binary_dilation(inside, np.ones((3, 3), bool)) & ~inside
            outside = ~(inside | dam)
            opening = (y == 12) & (x == 9)
            for height in (0., 1.75):
                for z in (4.*dam, dam*(4.+.8*(y % 2))):
                    for vote in (None, ~dam | opening, ~dam):
                        with self.subTest(shape=(rows, cols), high=height, all=vote is None):
                            p = plane(z+height*inside, vote)
                            self.check_grids(p, outside+2*inside, [0., height], np.zeros_like(dam))
            self.check_grids(plane(4.*(dam & ~opening)), (~dam | opening).astype(int),
                             [0.], np.zeros_like(dam))

    def test_measured_water_beside_missing_crests(self):
        for width, middle, y0 in ((1, 1, 12), (3, 2, 0)):
            y, x = np.indices((25, 24 + width*2 + middle))
            a, c = x < 12, x >= 12 + width*2 + middle
            b = (x >= 12+width) & (x < 12+width+middle)
            dam = ~(a | b | c)
            hit = dam & (y == y0)
            for h in (0., .5, 1.75):
                for missing in (hit, hit & (x < 12+width)):
                    for k in range(4):
                        with self.subTest(w=width, height=h, miss=missing.sum(), turn=k):
                            z = np.where(missing, np.nan, np.where(dam, 4., h*b))
                            p = plane(z, ~dam | hit, ~missing)
                            p['v'][dam & ~hit] = [8, 0, 8, 8, 0, 0, 0, 0]
                            self.check_grids({n: np.rot90(v, k) for n, v in p.items()},
                                             np.rot90(a+2*b+3*c, k), [0., h, 0.],
                                             np.rot90(missing, k))
            self.check_grids(plane(4.*(dam & ~hit)), (~dam | hit).astype(int), [0.],
                             np.zeros_like(hit))

    def test_crest_code_binds_screen_and_projection(self):
        import water_consensus
        from test_water_binding import BindingTests
        from coreio import X, load, save, sha, fingerprint
        from observation import persist
        from water_guard import copy_inputs
        case = BindingTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        name = 'scene_pipeline/water_crests.py'
        digest = sha(X/name)
        self.assertEqual(water_consensus.drivers()[name], digest)
        record = case.dest/'record.json'
        data = load(record)
        self.assertEqual(data['drivers'][name], digest)
        data['drivers'][name] = 'old'
        save(record, data)
        with self.assertRaises(ValueError):
            case.plan()
        persist(case.source/'semantic_votes.npz', scores=case.parts[3]['vote'])
        save(case.source/'domain.json', {})
        save(case.source/'evidence.json', {})
        save(case.root/'source.json', dict(files=[], digest=fingerprint([])))
        save(case.base/'qa.json', {})
        (case.base/'Scene.blend').write_bytes(b'test')
        child = case.work/'variant'
        child.mkdir()
        copy_inputs(case.root, child)
        file = child/'variant.json'
        data = load(file)
        self.assertEqual(data['crests'], digest)
        save(file, dict(data, crests='old'))
        with self.assertRaises(ValueError):
            copy_inputs(case.root, child)

    def test_terraced_crest_and_uninterrupted_slope(self):
        for width in (6, 12, 13):
            y, x = np.indices((25, 25+width))
            a, b = x < 12, x >= width+13
            dam = ~(a | b)
            for high in (4., 4.3, 4.6):
                z = np.where(a | b, b*1.75, np.where(x == 12+width, high, 4.))
                for k in range(4):
                    with self.subTest(width=width, turn=k, high=high):
                        self.check_grids(plane(np.rot90(z, k)), np.rot90(a+2*b, k),
                                         [0., 1.75], np.zeros_like(np.rot90(a, k)))
            z = .3*(x >= 12)+.15*b
            self.check_grids(plane(z), np.ones_like(x), [.3], np.zeros_like(a))

    def test_missing_bank_does_not_change_channel_area_rule_or_child_receipt(self):
        import water_review as review
        from test_water_pools import project
        for length in (23, 24, 25):
            y, x = np.indices((length, 25))
            left, middle, right = x < 9, x == 10, x > 11
            dam = ~(left | middle | right)
            gap = (x == 9) & (y == 12)
            for both in (False, True):
                with self.subTest(length=length, both=both):
                    z = np.where(dam, 4., 1.75*middle)
                    z[gap] = 0.
                    p = plane(z, ~dam | gap | ((y == 12) & both), ~gap)
                    p['v'][dam & (y != 12)] = [8, 0, 8, 8, 0, 0, 0, 0]
                    w, receipt = screen(*initial(p), p)
                    check_screen(w, receipt, p)
                    wet = (middle & (length >= 24)) | left | right
                    np.testing.assert_array_equal(w['w'] > 0, wet)
                    small = sum(r['cells'] for r in receipt['rejected']
                                if r['reason'] == 'small component')
                    self.assertEqual(small, length if length < 24 else 0)
                    land = np.where(wet, np.nan, 0.).astype('f')
                    a = dict(w=w['w'], level=w['level'], ambig=w['un'], src=(~wet).astype('u1'),
                             h=land, a=land, cls=wet*6)
                    no = np.zeros_like(wet)
                    votes = np.zeros(wet.shape+(7,), 'f')
                    grid = dict(num=12+no, agree=12+no, vote=votes)
                    ctx = a, w, p, grid, no, no
                    raw, refs = project(ctx)
                    delta, items = review.classify(*ctx, raw, refs)
                    self.assertFalse(delta['add'].any())
                    _, child, _ = review.update(a, w, dict(direct=no, reason=no.astype('u1')),
                                                p, grid, dict(scores=votes), delta)
                    ledger = review.body_records(w, receipt, child, delta, items, raw['groups'])
                    np.testing.assert_array_equal(child['body'], w['body'])
                    np.testing.assert_array_equal(child['level'], w['level'])
                    self.assertEqual(len(ledger), 3 if length >= 24 else 2)

    def test_partial_vote_does_not_hide_rest_of_measured_barrier(self):
        for width in (2, 6, 14):
            y, x = np.indices((25, 24+width))
            a, b = x < 12, x >= 12+width
            dam = ~(a | b)
            for length in (11, 12, 24, 25):
                hit = (y < length) & (x == 12)
                p = plane(np.where(dam, 4., b*1.75), ~dam | hit)
                p['v'][dam & ~hit] = [8, 0, 8, 8, 0, 0, 0, 0]
                for turn in range(4):
                    with self.subTest(width=width, n=length, rotation=turn):
                        q = {key: np.rot90(v, turn) for key, v in p.items()}
                        self.check_grids(q, np.rot90(a+2*b, turn), [0., 1.75],
                                         np.zeros_like(q['good']))
                        initial_grid, receipt = initial(q)
                        np.testing.assert_array_equal(initial_grid['barrier'], np.rot90(hit, turn))
                        self.assertEqual(receipt['rejected'], [dict(cells=length,
                                                                    reason='elevated barrier')])

    def test_valley_interior_is_not_its_own_rim(self):
        y, x = np.indices((25, 25))
        a, b, c = x < 9, x == 10, x > 11
        dam = ~(a | b | c)
        for height in (.23, .24, .40):
            for offset in (0, 2):
                for vote in (~dam | (y == 12), np.ones_like(dam), ~dam | ((x == 9) & (y == 12))):
                    with self.subTest(h=height, start=9+offset, count=vote.sum()):
                        z = 4.*dam
                        z[9+offset:12+offset, 10] = [-height, height, -height]
                        p = plane(z, vote)
                        p['v'][dam & ~vote] = [8, 0, 8, 8, 0, 0, 0, 0]
                        self.check_grids(p, a+2*b+3*c, [0., 0., 0.], np.zeros_like(dam))

    def test_intersection_cannot_supply_the_reference_water_level(self):
        for n, lo, rise, width, h in ((25, 9, 0., 7, (0.,)*4),
                                      (33, 10, .25, 6, (0., .3, 1.75, 2.5))):
            for turn in range(4):
                y, x = np.rot90(np.indices((n, n)), turn, axes=(1, 2))
                start = lo + np.floor(y*rise)
                middle = (n-width)//2
                dry = ((x >= start) & (x < start+width)) | ((y >= middle) & (y < middle+width))
                pool = (x >= start).astype(int)+2*(y >= middle)
                z = np.where(dry, 4., np.choose(pool, h))
                cross = (y == 5) | (x == 5) | (x == n-5) | (y == n-5)
                for vote in (None, ~dry, ~dry | cross):
                    with self.subTest(size=n, k=turn, full=vote is None):
                        self.check_grids(plane(z, vote), (~dry)*(pool+1), h, np.zeros_like(dry))
                with self.subTest(size=n, k=turn, opening=True):
                    wet = ~dry | cross
                    self.check_grids(plane(4.*~wet), wet.astype(int), [0.], np.zeros_like(wet))

    def test_junction_keeps_real_basin_and_its_level(self):
        y, x = np.indices((49, 49))
        start = 10+y//4
        dam = ((x >= start) & (x < start+5)) | ((y >= 18) & (y < 31))
        centre = (x > start) & (x < start+4) & (y > 18) & (y < 30)
        pool = (x >= start).astype(int)+2*(y >= 18)
        z = np.where(centre, 1.75, 4.*dam)
        self.check_grids(plane(z), (~dam)*(pool+1)+5*centre, [0., 0., 0., 0., 1.75],
                         np.zeros_like(dam))

    def test_missing_profile_before_crossing_blocks_proposals_and_writes(self):
        import water_review as review
        from test_water_pools import project
        y, x = np.indices((33, 33))
        first, other = (x < 13) & (y < 13), (x >= 20) & (y < 13)
        dry = ((x >= 13) & (x < 20)) | ((y >= 13) & (y < 19))
        hit = (y == 12) & dry
        no = np.zeros_like(hit)
        for state in ('valid', 'missing', 'open'):
            with self.subTest(state=state):
                gap = hit & (state == 'missing')
                z = np.where(gap, np.nan, 4.*(dry & ~(hit & (state == 'open'))))
                p = plane(z, first, ~gap)
                p['v'][~first] = [12, 0, 12, 12, 8, 2, 8, 8]
                g, r = screen(*initial(p), p)
                check_screen(g, r, p)
                land = np.where(first, np.nan, 0.).astype('f')
                a = dict(w=g['w'], level=g['level'], ambig=g['un'], src=(~first).astype('u1'),
                         h=land, a=land, cls=first*6)
                vote = np.zeros(hit.shape+(7,), 'f')
                grid = dict(num=12+no, agree=12+no, vote=vote)
                context = a, g, p, grid, no, no
                raw, refs = project(context)
                claim = (other | hit) & (state == 'open')
                np.testing.assert_array_equal(raw['groups'] > 0, first | claim)
                delta, items = review.classify(*context, raw, refs)
                np.testing.assert_array_equal(delta['add'], claim)
                _, child, _ = review.update(a, g, dict(direct=no, reason=no.astype('u1')),
                                            p, grid, dict(scores=vote), delta)
                ledger = review.body_records(g, r, child, delta, items, raw['groups'])
                np.testing.assert_array_equal(child['body'], (first | claim).astype(int))
                self.assertEqual(ledger[0]['cells'], int((first | claim).sum()))

    def test_crossing_of_uneven_surfaces_requires_both_measured_arms(self):
        for angle, width, rows in ((0., 1, 4), (.25, 7, 6), (.5, 2, 10)):
            for k in range(4):
                y, x = np.rot90(np.indices((49, 49)), k, axes=(1, 2))
                start = 10+np.floor(angle*y)
                middle = (49-rows)//2
                dam = ((x >= start) & (x < start+width)) | ((y >= middle) & (y < middle+rows))
                pool = (x >= start).astype(int)+2*(y >= middle)
                h = [0., .3, 1.75, 2.5]
                z = np.where(dam, 4.+.8*(y % 2), np.choose(pool, h))
                with self.subTest(width=width, k=k):
                    self.check_grids(plane(z), (pool+1)*~dam, h, np.zeros_like(dam))
                    open_water = ~dam | (y == 5) | (x == 5)
                    # The bottom-right pond is still separated.
                    expected = open_water.astype(int) + (open_water & (pool == 3))
                    self.check_grids(plane((4.+.8*(y % 2))*~open_water), expected,
                                     [0., 0.], np.zeros_like(dam))

    def test_terraced_crossing_and_displaced_short_arms(self):
        for n, width, rows, slope in ((39, 4, 15, 0.), (25, 6, 15, .25),
                                      (25, 15, 1, .25), (25, 8, 12, .25)):
            for k in range(4):
                y, x = np.rot90(np.indices((n, n)), k, axes=(1, 2))
                start = (n-width)//2 + np.floor((y-n//2)*slope)
                top = (n-rows)//2
                dam = ((x >= start) & (x < start+width)) | ((y >= top) & (y < top+rows))
                h = [0., .3, 1.75, 2.5]
                pool = (x >= start).astype(int)+2*(y >= top)
                for raised in (x >= start+width//2, x < start+width//2, x % 2):
                    with self.subTest(size=n, w=width, k=k, n=int(raised.sum())):
                        z = np.where(dam, 4.+.6*raised, np.choose(pool, h))
                        self.check_grids(plane(z), (1+pool)*~dam, h, np.zeros_like(dam))

    def test_high_ring_is_not_a_continuation_of_an_external_dam(self):
        from scipy import ndimage as nd
        y, x = np.indices((39, 39))
        mid = (x >= 15) & (x < 23) & (y >= 15) & (y < 23)
        rim = nd.binary_dilation(mid, np.ones((3, 3), bool)) & ~mid
        hit = (y == 16) & (x == 14)
        for both in (False, True):
            arms = (x == 18) & ((y < 14) | ((y >= 24) & both))
            water = ~(arms | rim)
            outside = water & ~mid
            expected = outside.astype(int) + both*(outside & (x > 18)) + (2+int(both))*mid
            for h in (3.4, 3.6, 4., 4.5):
                for votes in (water, water | hit, np.ones_like(water)):
                    with self.subTest(arms=both, h=h, n=votes.sum()):
                        p = plane(6.*rim+4.*arms+h*mid, votes)
                        p['v'][~votes] = [8, 0, 8, 8, 0, 0, 0, 0]
                        self.check_grids(p, expected, [0.]*(1+int(both))+[h], np.zeros_like(mid))

    def test_junction_needs_a_second_arm_even_without_a_basin(self):
        from scene_pipeline.water_crests import _junctions
        y, x = np.indices((17, 23))
        band = (y >= 7) & (y < 10)
        upper, lower = (y < 7) & (x == 9), (y >= 10) & (x == 14)
        z = (band | upper | lower)*4.
        for arm in (upper, lower, upper | lower):
            for good in (np.ones_like(arm), y != 8):
                candidate = _junctions(arm, z, good)
                np.testing.assert_array_equal(candidate, band & good.all() & (arm == (upper | lower)).all())

    def test_clipped_channel_observed_across_two_arms(self):
        from scipy import ndimage as nd
        for mirror in (1, -1):
            for k in range(4):
                y, x = np.rot90(np.indices((39, 39))[:, :, ::mirror], k, axes=(1, 2))
                for down in (True, False):
                    if down:
                        floor = (x >= 15) & (x < 23) & (y >= 15)
                        hit = (y == 16) & (x == 14)
                    else:
                        floor = (y >= 15) & (y < 23) & (x < 23)
                        hit = (y == 16) & (x == 23)
                    rim = nd.binary_dilation(floor, np.ones((3, 3), bool)) & ~floor
                    arms = (x == 18) & ((y < 14) | ((y >= 24) & (not down)))
                    water = ~(arms | rim)
                    sides = 1+(x > 18).astype(int) if down else np.where(x > 18, 2, 1+2*(y >= 24))
                    values = [0.] * (2 if down else 3)
                    expect = np.where(floor, len(values)+1, sides)*water
                    for height in (3.4, 4., 4.5):
                        with self.subTest(k=k, mirror=mirror, down=down, h=height):
                            p = plane(6.*rim+4.*arms+height*floor, water | hit)
                            p['v'][~(water | hit)] = [8, 0, 8, 8, 0, 0, 0, 0]
                            self.check_grids(p, expect, values+[height], np.zeros_like(floor))

    def test_extra_vote_outside_the_channel_cannot_overrule_its_measured_floor(self):
        from scipy import ndimage as nd
        import water_review as review
        from test_water_pools import project
        y, x = np.indices((39, 39))
        floor = (y >= 15) & (y < 23) & (x < 23)
        rim = nd.binary_dilation(floor, np.ones((3, 3), bool)) & ~floor
        arms = (x == 18) & ((y < 14) | (y >= 24))
        extra = floor & (x == 22)
        whole = ~(arms | rim)
        before = whole & ~extra
        no = np.zeros_like(floor)
        for hit in (no, (y == 16) & (x == 23)):
            p = plane(6.*rim+4.*arms+4.*floor, before)
            p['v'][~before] = [8, 0, 8, 8, 0, 0, 0, 0]
            p['v'][extra | hit] = [12, 0, 12, 12, 8, 2, 8, 8]
            parent, receipt = screen(*initial(p), p)
            check_screen(parent, receipt, p)
            np.testing.assert_array_equal(parent['w'] > 0, before)
            h = np.where(before, np.nan, 0.).astype('f')
            a = dict(w=parent['w'], level=parent['level'], ambig=parent['un'],
                     src=(~before).astype('u1'), h=h, a=h, cls=before*6)
            scores = np.zeros(h.shape+(7,), 'f')
            grid = dict(num=12+no, agree=12+no, vote=scores)
            parts = a, parent, p, grid, no, no
            raw, refs = project(parts)
            np.testing.assert_array_equal(raw['groups'] > 0, whole)
            delta, items = review.classify(*parts, raw, refs)
            np.testing.assert_array_equal(delta['add'], extra)
            _, child, _ = review.update(a, parent, dict(direct=no, reason=no.astype('u1')),
                                        p, grid, dict(scores=scores), delta)
            rows = review.body_records(parent, receipt, child, delta, items, raw['groups'])
            self.assertEqual(len(rows), 4)
            np.testing.assert_array_equal(child['w'] > 0, whole)
            np.testing.assert_array_equal(child['level'][floor], 4.)
            np.testing.assert_array_equal(child['body'][floor], parent['body'][floor & before][0])

    def test_measured_end_stops_a_raised_crossing_across_a_single_file_channel(self):
        from scipy import ndimage as nd
        for k in range(4):
            y, x = np.rot90(np.indices((39, 39)), k, axes=(1, 2))
            floor = (y == 15) & (x < 24)
            rim = nd.binary_dilation(floor, np.ones((3, 3), bool)) & ~floor
            arm = (x == 18) & ((y < 14) | (y >= 17))
            water = ~(arm | rim)
            tag = np.where(floor, 4, np.where(x > 18, 2, 1+2*(y >= 17)))
            p = plane(6.*rim+4.*(floor | arm), water | ((y == 15) & (x == 24)))
            p['v'][p['v'][..., 4] == 0] = [8, 0, 8, 8, 0, 0, 0, 0]
            self.check_grids(p, water*tag, [0., 0., 0., 4.], np.zeros_like(water))

    def test_floor_support_continues_around_a_fully_observed_turn(self):
        from scipy import ndimage as nd
        for mirror in (1, -1):
            for k in range(4):
                y, x = np.rot90(np.indices((39, 39))[:, :, ::mirror], k, axes=(1, 2))
                for turn, width in ((9, 2), (11, 2), (12, 2), (9, 3), (15, 1)):
                    edge = turn+width
                    floor = (y < edge) & (x < edge) & ((x >= turn) | (y >= turn))
                    rim = nd.binary_dilation(floor, np.ones((3, 3), bool)) & ~floor
                    arm = (x == 4) & ~floor & ~rim
                    water = ~(arm | rim)
                    outside = 1+(x > 4).astype(int)+2*((x >= edge) | (y >= edge))
                    tag = water*np.where(floor, 5, outside)
                    for h in (3.4, 4., 4.5):
                        with self.subTest(flip=mirror, k=k, turn=turn, width=width, h=h):
                            p = plane(6.*rim+4.*arm+h*floor, water | ((x == 4) & (y == 0)))
                            p['v'][p['v'][..., 4] == 0] = [8, 0, 8, 8, 0, 0, 0, 0]
                            self.check_grids(p, tag, [0.]*4+[h], np.zeros_like(water))

    def test_orphan_vote_beyond_bend_cannot_block_valid_extension(self):
        from scipy import ndimage as nd
        import water_review as review
        from test_water_pools import project
        y, x = np.indices((39, 39))
        floor = (y < 11) & (x < 11) & ((x >= 9) | (y >= 9))
        rim = nd.binary_dilation(floor, np.ones((3, 3), bool)) & ~floor
        arm = (x == 4) & ~(floor | rim)
        water = ~(arm | rim)
        extra = floor & (x == 0)
        seed = water & ~extra
        no = np.zeros_like(seed)
        for hit in (no, (x == 4) & (y == 0)):
            p = plane(6.*rim+4.*(floor | arm), seed)
            p['v'][~seed] = [8, 0, 8, 8, 0, 0, 0, 0]
            p['v'][extra | hit] = [12, 0, 12, 12, 8, 2, 8, 8]
            w, book = screen(*initial(p), p)
            check_screen(w, book, p)
            np.testing.assert_array_equal(w['w'] > 0, seed)
            grade = np.where(seed, np.nan, 0.).astype('f')
            a = dict(w=w['w'], level=w['level'], ambig=w['un'], src=(~seed).astype('u1'),
                     h=grade, a=grade, cls=seed*6)
            scores = np.zeros(x.shape+(7,), 'f')
            grid = dict(num=12+no, agree=12+no, vote=scores)
            parts = a, w, p, grid, no, no
            raw, groups = project(parts)
            np.testing.assert_array_equal(raw['groups'] > 0, water)
            delta, items = review.classify(*parts, raw, groups)
            np.testing.assert_array_equal(delta['add'], extra)
            _, child, _ = review.update(a, w, dict(direct=no, reason=no.astype('u1')),
                                        p, grid, dict(scores=scores), delta)
            rows = review.body_records(w, book, child, delta, items, raw['groups'])
            self.assertEqual(len(rows), 5)
            np.testing.assert_array_equal(child['w'] > 0, water)
            np.testing.assert_array_equal(child['level'][floor], 4.)
            np.testing.assert_array_equal(child['body'][floor], w['body'][floor & seed][0])

    def test_unobserved_bend_in_floor_and_at_outer_corner(self):
        from scipy import ndimage as nd
        for k in range(4):
            for width, direction in ((2, 1), (3, 1), (5, -1)):
                y, x = np.rot90(np.indices((39, 39)), k, axes=(1, 2))
                s = 15+direction*((x < 5).astype(int)-(x > 5).astype(int))
                floor = (s <= y) & (y < s+width) & (x < 27)
                rim = nd.binary_dilation(floor, np.ones((3, 3), bool)) & ~floor
                arm = (x == 18) & ~(floor | rim)
                water = ~(arm | rim)
                high = 6.*rim+4.*(floor | arm)
                outside = np.where(x > 18, 2, 1+2*(y >= 17))
                tip = (x == 27) & (y == 14-direction)
                for case in ('unknown', 'channel', 'open', 'solid'):
                    with self.subTest(k=k, w=width, state=case):
                        extra = tip & (case == 'open')
                        missing = ((y == 15) & (x == 5) & (case == 'channel')) | (tip & (case == 'unknown'))
                        h = np.where(extra, 0., high)
                        p = plane(h, water | tip, ~missing)
                        p['v'][~(water | tip)] = [8, 0, 8, 8, 0, 0, 0, 0]
                        expected = np.where(floor, 4, outside)*(water | extra)
                        self.check_grids(p, expected, [0., 0., 0., 4.], tip & missing)

    def test_corner_requires_two_compatible_arms_and_a_lower_shared_shoulder(self):
        from scene_pipeline.water_crests import _corner_void
        y, x = np.indices((7, 7))
        gap = (y == 3) & (x == 3)
        up, across = (x == 3) & (y < 3), (y == 3) & (x < 3)
        for cause in ('both', 'step', 'unseen', 'short', 'height', 'observed'):
            valid = ~gap if cause != 'observed' else np.ones_like(gap)
            arm = up.copy()
            h = np.where(up | across, 6., 4.)
            if cause == 'step':
                h[2, 2] = 6.
            if cause == 'unseen':
                valid[2, 2] = False
            if cause == 'short':
                arm[0, 3] = False
            if cause == 'height':
                h[3, 0] = 7.5
            np.testing.assert_array_equal(_corner_void(arm, across, h, valid), gap & (cause == 'both'))

    def test_unequal_arms_cannot_veto_an_unmeasured_corner(self):
        from scipy import ndimage as nd
        for k in range(4):
            y, x = np.rot90(np.indices((39, 39)), k, axes=(1, 2))
            s = 15 - (x < 5).astype(int) + (x > 5)
            floor = (s <= y) & (y < s+5) & (x < 27)
            rim = nd.binary_dilation(floor, np.ones((3, 3), bool)) & ~floor
            arm = (x == 18) & ~(floor | rim)
            wet = ~(arm | rim)
            tip = (x == 27) & (y == 15)
            outside = np.where(x > 18, 2, 1+2*(y >= 17))
            for change in ((x == 27) & rim, (x == 27) & (y == 17)):
                z = np.where(change, 7.5, 6.*rim+4.*(floor | arm))
                p = plane(z, wet | tip, ~tip)
                p['v'][~(wet | tip)] = [8, 0, 8, 8, 0, 0, 0, 0]
                expected = np.where(floor, 4, outside)*(wet | tip)
                self.check_grids(p, expected, [0., 0., 0., 4.], np.zeros_like(tip))

    def test_remote_missing_height_does_not_turn_a_measured_opening_into_a_gap(self):
        from scene_pipeline.water_crests import _corner_void
        y, x = np.indices((7, 7))
        upright = (x == 3) & (y < 3)
        across = (y == 3) & (x < 3)
        high = 6.*(upright | across)
        valid = (x != 6) | (y != 6)
        for k in range(4):
            observed = [np.rot90(a, k) for a in (upright, across, high, valid)]
            if k % 2:
                observed[:2] = observed[1::-1]
            self.assertFalse(_corner_void(*observed).any())

    def test_missing_flanks_do_not_make_a_high_saddle_part_of_the_pool_floor(self):
        for k in range(4):
            y, x = np.rot90(np.indices((25, 25)), k, axes=(1, 2))
            for both in (False, True):
                for vote_ridge in (False, True):
                    with self.subTest(k=k, sides=both, votes=vote_ridge):
                        dam = x == 12
                        saddle = dam & (y == 12)
                        higher = dam & (abs(y-12) == 1)
                        missing = (y == 12) & ((x == 11) | ((x == 13) & both))
                        z = np.where(dam, 4.+.6*higher, 1.75*(x > 12))
                        z[missing] = np.nan
                        votes = (~dam | saddle) | vote_ridge
                        p = plane(z, votes, ~missing)
                        self.check_grids(p, (x < 12)+2*(x > 12), [0., 1.75], np.zeros_like(dam))

    def test_inferred_floor_gap_cannot_connect_different_measured_heights(self):
        from scene_pipeline.water_crests import _basin_floor
        y, x = np.indices((10, 25))
        target = (x == 12) & (y == 4)
        water = (x < 11) | target
        water[4, 11] = True
        valid = water.copy()
        valid[4, 11] = False
        floor = water & valid
        for h in (0., .46, .48, 1.75):
            actual = _basin_floor(target, ~water, h*target, valid, water, 24)
            np.testing.assert_array_equal(actual, floor & (h <= .46))

    def test_high_notch_cannot_borrow_a_lower_transverse_trough(self):
        for k in range(4):
            for flip in (1, -1):
                y, x = np.rot90(np.indices((25, 25))[:, :, ::flip], k, axes=(1, 2))
                edge = 12 + abs(y-12)//2
                dam = (x >= edge) & (x < edge+2)
                notch = (x == 13) & ((y == 13) | (y == 14))
                for h, dip in ((1.75, 3.4), (.30, 3.4), (0., 0.)):
                    for full in (False, True):
                        with self.subTest(k=k, flip=flip, h=h, dip=dip, full=full):
                            votes = ~dam | notch | full
                            z = np.where(dam, 4., h*(x >= edge+2))
                            z[notch] = dip
                            p = plane(z, votes)
                            p['v'][~votes] = [8, 0, 8, 8, 0, 0, 0, 0]
                            if dip == 0.:
                                self.check_grids(p, (~dam | notch).astype(int), [0.], np.zeros_like(dam))
                            else:
                                self.check_grids(p, (x < edge)+2*(x >= edge+2), [0., h],
                                                 np.zeros_like(dam))

    def test_connected_missing_returns_cannot_join_distinct_floors(self):
        y, x = np.indices((25, 25))
        edge = 12 - np.minimum(abs(y-7), 4)
        a, b = x < edge, x >= edge+4
        gap = np.zeros_like(a)
        gap[(6, 7, 7, 10, 17), (10, 10, 11, 8, 12)] = True
        z = np.where(a, 0., np.where(b, 1.75, 4.))
        z[gap] = np.nan
        for k in range(4):
            for flip in (1, -1):
                h, valid, labels = (np.rot90(v[:, ::flip], k) for v in (z, ~gap, a+2*b))
                with self.subTest(k=k, flip=flip):
                    self.check_grids(plane(h, good=valid), labels, [0., 1.75], np.zeros_like(gap))

    def test_neighbouring_gaps_only_link_compatible_measured_contacts(self):
        from scene_pipeline.water_crests import _basin_floor
        y, x = np.indices((10, 20))
        base = (x < 10) | ((x == 10) & (y == 4))
        gap = (y == 5) & ((x == 10) | (x == 11))
        tip = ((x == 12) & ((y == 5) | (y == 6))) | ((x == 11) & (y == 6))
        valid = base | tip
        wet = valid | gap
        for h in (0., .46, .48, 1.75):
            actual = _basin_floor(tip, ~wet, h*tip, valid, wet, 24)
            np.testing.assert_array_equal(actual, valid & (h <= .46))
