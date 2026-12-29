"""Independent shore evidence in votes.water and water_guard.screen (#88)."""
from copy import deepcopy
import unittest
import numpy as np

from test_water_regions import initial, plane
from water_guard import screen


def pool(rows=(4,), offset=(0, 0)):
    y, x = np.indices((50+offset[0], 50+offset[1]))
    x, y = x-offset[1], y-offset[0]
    columns = (x >= 5) & (x < 45)
    water = columns & (y >= 5) & (y < 45)
    contact = np.isin(y, rows) & columns
    return plane(np.full(x.shape, 2.), water, water | contact)


def single_detector(p):
    p['v'][:, :, 7] = 0
    return p


class ShoreEvidence(unittest.TestCase):
    def check(self, p, positive, *, banks=None, samples=None):
        mask = p['v'][:, :, 4] > 0
        c, r = initial(p)
        self.assertEqual(len(r['bodies']), 1)
        row = r['bodies'][0]
        np.testing.assert_array_equal(c['w'] > 0, mask)
        self.assertEqual(row['cells'], int(mask.sum()))
        self.assertEqual(row['source'], 'inferred' if positive else 'temporary')
        np.testing.assert_array_equal(c['level'][mask], 2.)
        out, log = screen(c, r, p)
        self.assertEqual(log['bodies'][0]['consistent_shore'], positive)
        np.testing.assert_array_equal(out['w'], c['w'])
        if samples is not None:
            self.assertEqual(row['edge_support'], samples)
        if banks is not None:
            self.assertEqual(row['shore']['banks'], banks)
        self.assertEqual(row['shore']['pairs'], int(positive))
        self.assertEqual(row['shore'], log['bodies'][0]['shore'])

    def test_w05_extra_row_is_not_another_bank(self):
        for rows in [(3, 4), (4,), (2, 3, 4)]:
            with self.subTest(rows=rows):
                self.check(pool(rows), False, banks=1, samples=40*len(rows))

    def test_w06_two_visible_banks_then_occluded(self):
        p = pool((4, 45))
        self.check(p, True, banks=2, samples=80)
        p['good'][45] = False
        self.check(p, False, banks=1, samples=40)

    def test_rotations_reflections_and_translation(self):
        for added in ((), (45,)):
            p = pool((3, 4) + added, (7, 12))
            for k in range(4):
                for flip in (1, -1):
                    with self.subTest(added=added, k=k, flip=flip):
                        q = {key: np.rot90(a[:, ::flip], k) for key, a in p.items()}
                        self.check(q, bool(added), banks=1+len(added))

    def test_corner_is_not_opposition(self):
        p = pool((3, 4))
        p['good'][5:45, 3:5] = True
        self.check(p, False)

    def test_diagonal_side_and_diagonal_pair(self):
        y, x = np.indices((100, 100))
        for slope in (1, 2):
            u = y*slope-x
            strip = (x >= 10) & (x <= 70)
            water = strip & (u >= 5) & (u <= 19)
            for both in (False, True):
                bank = strip & ((u < 5) | ((u > 19) & both))
                with self.subTest(slope=slope, both=both):
                    self.check(plane(np.full(y.shape, 2.), water, bank | water), both)

    def test_single_circular_arc_is_not_opposition(self):
        y, x = np.indices((100, 100))
        wet = (x-50)**2 + (y-50)**2 <= 40**2
        self.check(plane(np.full(x.shape, 2.), wet, wet | (y < 50)), False)

    def test_only_island_rim_cannot_establish_two_banks(self):
        y, x = np.indices((90, 90))
        island = ((x-45)**2 + (y-45)**2 <= 24**2)
        water = (abs(y-45) <= 39) & (abs(x-45) <= 39) & ~island
        self.check(plane(np.full(x.shape, 2.), water, water | island), False)

    def test_no_chord_across_dry_island_or_missing_strip(self):
        for touches in (False, True):
            p = pool((4, 45))
            end = 45 if touches else 44
            p['v'][24:26, 6:end] = 0
            p['good'][24:26, 6:end] = False
            # A single continuous line cannot corroborate both banks.
            with self.subTest(peninsula=touches):
                self.check(p, False)

    def test_banks_need_overlapping_footprints(self):
        p = pool((4, 45))
        p['good'][4, 24:] = False
        p['good'][45, :25] = False
        self.check(p, False)

    def test_partial_occlusion_preserves_supported_cross_sections(self):
        p = pool((4, 45))
        p['good'][45, 5:15] = False
        self.check(p, True, banks=2)

    def test_conflicting_banks_or_nonfinite_contacts_cannot_support(self):
        for north, south in [(1.75, 2.25), (2., 2.53), (2., np.nan), (2., np.inf)]:
            p = pool((4, 45))
            p['z'][4], p['z'][45] = north, south
            with self.subTest(north=north, south=south):
                self.check(p, False)

    def test_visibility_loss_cannot_be_hidden_by_a_second_land_row(self):
        p = pool((4, 46))
        self.check(p, False)

    def test_one_detector_needs_two_actual_banks(self):
        for rows in ((3, 4), (4, 45)):
            with self.subTest(rows=rows):
                p = single_detector(pool(rows))
                c, r = initial(p)
                self.assertEqual(r['bodies'][0]['source'], 'temporary')
                g, s = screen(c, r, p)
                kept = 45 in rows
                self.assertEqual(s['cells'], 1600 if kept else 0)
                self.assertEqual(s['disputed_cells'], 0 if kept else 1600)
                row = (s['bodies'] or s['rejected'])[0]
                self.assertEqual(row['consistent_shore'], kept)
                np.testing.assert_array_equal(g['disputed'], (c['w'] > 0) & ~np.bool_(kept))

    def test_plausible_cached_sectors_and_pair_count_cannot_authorize(self):
        p = single_detector(pool((3, 4)))
        c, r = initial(p)
        r['bodies'][0].update(sectors=[2.]*4, shore=dict(banks=2, pairs=1))
        before = deepcopy(r)
        g, s = screen(c, r, p)
        self.assertFalse(g['w'].any())
        self.assertFalse(s['rejected'][0]['consistent_shore'])
        self.assertEqual(s['rejected'][0]['shore']['pairs'], 0)
        self.assertEqual(r, before)

    def test_stable_shore_must_still_be_visible_at_screen(self):
        p = pool((4, 45))
        c, r = initial(p)
        p['good'][45] = False
        with self.assertRaises(ValueError):
            screen(c, r, p)

    def test_fabricated_locked_record_missing_geometry_rejected(self):
        p = pool((3, 4))
        c, r = initial(p)
        c['w'][c['w'] > 0] = 2
        r['bodies'] = [dict(id=1, cells=1600, source='inferred', level=2., sectors=[])]
        with self.assertRaises(ValueError):
            screen(c, r, p)

    def test_long_arc_with_a_missing_sample_does_not_create_two_banks(self):
        y, x = np.indices((171, 171)) - 85
        wet = x*x+y*y <= 80**2
        self.check(plane(np.full(x.shape, 2.), wet, wet | ((y < 0) & (x != 0))), False)

    def test_two_opposing_arcs_can_be_used(self):
        y, x = np.indices((171, 171)) - 85
        wet = x*x+y*y <= 80**2
        self.check(plane(np.full(x.shape, 2.), wet, wet | (abs(x) > 52)), True)

    def test_conflicting_pair_is_not_hidden_by_another_axis(self):
        p = pool()
        p['good'][:] = True
        p['z'][4, 5:45] = 1.75
        p['z'][45, 5:45] = 2.25
        self.check(p, False)

    def test_external_votes_cannot_supply_shore_contact(self):
        p = pool((4, 45))
        p['v'][45, 5:45] = p['v'][44, 5:45]
        p['z'][45, 5:45] = 2.50
        c, r = initial(p)
        self.assertEqual(r['bodies'][0]['source'], 'temporary')
        self.assertEqual(r['bodies'][0]['cells'], 1600)
        self.assertFalse(screen(c, r, p)[1]['bodies'][0]['consistent_shore'])

    def test_only_preexisting_legacy_extensions_stay_temporary(self):
        y, x = np.indices((18, 35))
        codes = np.where(x < 10, 2, np.where(x < 20, 4, 0))
        p = plane(np.full(x.shape, 2.), np.zeros_like(x, bool))
        p['v'][:, :, 7] = 3
        c = dict(w=codes, body=codes//2, level=np.where(codes > 0, 2., np.nan),
                 un=np.zeros_like(x, bool))
        r = dict(bodies=[dict(id=1, cells=180, source='inferred', level=2., sectors=[]),
                         dict(id=2, cells=180, source='temporary', level=2., sectors=[2.]*3)],
                 rejected=[], cells=360)
        out, metadata = screen(c, r, p)
        np.testing.assert_array_equal(out['w'], c['w'])
        self.assertFalse(metadata['bodies'][1]['consistent_shore'])
        self.assertTrue(metadata['bodies'][1]['legacy_extension'])
        p['v'][:, 10:20, 4] = 3
        with self.assertRaises(ValueError):
            screen(c, r, p)

    def test_all_votes_occluded_is_not_a_visible_second_bank(self):
        p = pool((4, 45))
        p['v'][45, 5:45, :2] = 8
        self.check(p, False)

    def test_cached_pair_cannot_replace_stable_model_support(self):
        p = single_detector(pool((4, 45)))
        c, r = initial(p)
        self.assertEqual(r['bodies'][0]['shore']['pairs'], 1)
        c['w'][c['w'] > 0] = 2
        r['bodies'][0].update(source='inferred', ade2=1600)
        with self.assertRaises(ValueError):
            screen(c, r, p)

    def test_a_blocker_cannot_be_used_as_part_of_a_wet_crossing(self):
        p = pool((4, 45))
        c, r = initial(p)
        c['barrier'][25, 5:45] = True
        with self.assertRaises(ValueError):
            screen(c, r, p)

    def test_conflicting_two_cell_margin_vetoes_geometric_pair(self):
        p = pool((3, 4, 45, 46))
        p['z'][3] = 1.5
        p['z'][46] = 2.5
        for k in range(4):
            with self.subTest(rotation=k):
                q = {key: np.rot90(a, k) for key, a in p.items()}
                self.check(q, False, banks=2, samples=160)
                _, r = initial(q)
                shore = r['bodies'][0]['shore']
                self.assertEqual(shore['crossings'], 38)
                self.assertTrue(shore['margin_conflict'])
                self.assertAlmostEqual(np.ptp(shore['margin_medians']), .5)

    def test_margin_conflict_cannot_be_hidden_from_screen(self):
        p = single_detector(pool((3, 4, 45, 46)))
        c, r = initial(p)
        p['z'][3] = 1.5
        p['z'][46] = 2.5
        out, report = screen(c, r, p)
        self.assertFalse(out['w'].any())
        self.assertEqual(report['disputed_cells'], 1600)
        self.assertTrue(report['rejected'][0]['shore']['margin_conflict'])

    def test_insufficient_old_groups_cannot_veto_geometric_pair(self):
        wet = np.zeros((12, 24), bool)
        wet[3:-3, 3:-3] = True
        valid = wet.copy()
        valid[[2, -3], 3:-3] = True
        valid[[1, -2], 3:13] = True
        z = np.full(wet.shape, 2.)
        z[1, 3:13], z[-2, 3:13] = 1.5, 2.5
        p = plane(z, wet, valid)
        self.check(p, True, banks=2)
        _, report = initial(p)
        shore = report['bodies'][0]['shore']
        self.assertEqual(len(shore['margin_medians']), 2)
        self.assertFalse(shore['margin_conflict'])

    def test_legacy_equal_height_double_bank_can_be_reverified(self):
        p = pool((4, 45))
        c, r = initial(p)
        row = r['bodies'][0]
        del row['shore']
        row['sectors'] = [2.]*4  # 8c559f7 output on this exact W06 grid
        out, log = screen(c, r, p)
        np.testing.assert_array_equal(c['w'], out['w'])
        self.assertTrue(log['bodies'][0]['consistent_shore'])
        row['sectors'][0] = 2.1
        with self.assertRaises(ValueError):
            screen(c, r, p)

    def test_stored_stable_shore_needs_compatible_interior(self):
        p = pool((4,45))
        c, r = initial(p)
        self.assertEqual(r['bodies'][0]['source'], 'inferred')
        p['z'][5:45,5:45] += 10.
        with self.assertRaises(ValueError):
            screen(c, r, p)

    def test_short_conflicting_bank_is_still_counterevidence(self):
        for count in (10, 12, 17, 18):
            with self.subTest(count=count):
                p = pool((4,45))
                p['good'][15:15+count,3:5] = True
                p['good'][15:15+count,45:47] = True
                p['z'][:, 4] = 1.75
                p['z'][:,45] = 2.25
                self.check(p, False)

    def test_reprojection_candidate_cannot_be_a_dry_bank(self):
        p = pool((4,45))
        p['v'][45,5:45] = [12,0,12,12,10,2,10,10]
        c, r = initial(p)
        self.assertEqual(r['bodies'][0]['source'], 'temporary')
        self.assertEqual(r['bodies'][0]['shore']['pairs'], 0)
        self.assertFalse(screen(c,r,p)[1]['bodies'][0]['consistent_shore'])

    def test_repeated_screen_keeps_original_disputed_pool(self):
        p = plane(np.full((6,13),2.))
        p['v'][:,7:,7] = 0
        p['v'][:,6] = [12,0,12,12,10,2,10,10]
        c, r = initial(p)
        a, b = screen(c,r,p)
        self.assertEqual(b['disputed_cells'],36)
        again, info = screen(a,b,p)
        np.testing.assert_array_equal(a['disputed'],again['disputed'])
        self.assertEqual(info['disputed_cells'],36)
        self.assertEqual(info['before'],72)
        a['disputed'][:] = False
        with self.assertRaises(ValueError):
            screen(a,b,p)
