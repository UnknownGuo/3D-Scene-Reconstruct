"""The W2 inspector needs the quality of both the old and the new model."""

import shutil
import unittest
from unittest.mock import patch

import numpy as np

import check_water_review as check
import coarse_reader
from coreio import load, save, sha
from observation import arrays, persist
from scene_pipeline import water_state
import test_water_seal as seal
import water_review


class Baseline(unittest.TestCase):
    def setUp(self):
        f = self.f = seal.Assembly()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.parent = f.root

    def stage(self):
        try:
            self.dest = self.f.staged()
        except ValueError as exc:
            self.fail(f'valid quality reference rejected {exc}')
        self.out = self.dest/'assembly'
        self.approved = self.dest/'diagnostics/water_checked.json'

    def inspect(self):
        check.inspect(self.dest.parent.name, self.parent.name, self.dest.name)

    def reopen(self):
        return coarse_reader.water_receipts(self.dest, sha(self.out/'Scene.blend'))

    def test_original_assembly_record_cannot_describe_the_changed_land(self):
        self.stage()
        shutil.copyfile(self.f.out/'coarse.json', self.out/'coarse.json')
        with self.assertRaisesRegex(ValueError, 'reopened assembly changed'):
            self.inspect()
        self.assertFalse(self.approved.exists())

    def test_missing_domain_during_review_cannot_create_a_detached_approval(self):
        self.stage()
        replay = check.replay

        def drop(*args, **kwargs):
            result = replay(*args, **kwargs)
            (self.parent/'map/domain.json').unlink()
            return result

        with patch.object(check, 'replay', side_effect=drop):
            with self.assertRaisesRegex(ValueError, 'missing water survey'):
                self.inspect()
        self.assertFalse(self.approved.exists())

    def test_swapped_parent_cannot_cover_loss_of_the_nearby_anchors(self):
        self.stage()
        child = self.dest/'diagnostics/health.json'
        save(child, dict(load(child), no_nearby_anchor=1))
        with self.assertRaisesRegex(ValueError, 'regression'):
            self.inspect()
        shutil.copyfile(child, self.parent/'diagnostics/health.json')
        with self.assertRaisesRegex(ValueError, 'quality|parent'):
            self.inspect()
        self.assertFalse(self.approved.exists())

    def test_parent_quality_cannot_change_at_inspection_or_later(self):
        self.stage()
        for phase in ('review', 'reader'):
            if phase == 'reader':
                self.inspect()
                self.assertEqual(self.reopen()[0]['added'], 24)
            for key in ('assembly/qa.json', 'diagnostics/health.json'):
                path = self.parent/key
                content = path.read_bytes()
                path.write_bytes(content + b' ')
                with self.subTest(phase=phase, key=key), self.assertRaisesRegex(ValueError, 'quality|parent'):
                    (self.reopen if phase == 'reader' else self.inspect)()
                path.write_bytes(content)
                self.assertEqual(self.approved.exists(), phase == 'reader')

    def test_write_only_road_veto_never_becomes_a_direct_observation(self):
        _, mat, road = self.f.parent()
        extra = np.roll(road, 5, axis=0)
        persist(self.f.out/'materials.npz', **dict(mat, direct=road | extra))
        self.stage()
        change = arrays(self.out/'water_evidence.npz')
        np.testing.assert_array_equal(change['add'], self.f.example.target & ~(extra | road))
        np.testing.assert_array_equal(change['direct'], road)
        np.testing.assert_array_equal(change['late_protection'], extra)
        np.testing.assert_array_equal(arrays(self.out/'materials.npz')['direct'], road)
        self.inspect()
        proof, audit = self.reopen()
        self.assertEqual(audit['road_protected'], 8)
        self.assertEqual(proof['direct_preserved'], 4)
        self.assertEqual(proof['detail'][0]['retained_direct'], 4)
        self.assertEqual(proof['detail'][0]['late_protection'], 4)
        self.assertEqual(load(self.out/'materials.json')['road_direct'], 4)

    def test_cross_check_the_diagnostic_against_its_own_inputs(self):
        self.stage()
        land = arrays(self.out/'land.npz')
        model = sha(self.out/'Scene.blend')
        path = self.dest/'diagnostics/health.json'
        renderer = self.out/'qa.json'
        qa = dict(load(renderer), contact={'axle':[.199, .2, None]})
        basic = dict(load(path), water=int((land['w'] > 0).sum()),
                     building_records=[dict(edge_cells=0)], no_nearby_anchor=1)
        for field, value in (('sha', 'foreign'), ('errors', ['invalid'])):
            save(renderer, dict(qa, **{field:value}))
            with self.subTest(qa=field), self.assertRaisesRegex(ValueError, 'quality'):
                water_state.quality(self.dest, model, land)
        save(renderer, qa)
        for key, value in (('sha', 'other'), ('water', 0), ('no_nearby_anchor', 0),
                           ('wheel_gt20cm', -1), ('unresolved_water', 1),
                           ('tree_gt40cm', False), ('missing_contacts', 1),
                           ('building_records', [dict(edge_cells=False)])):
            save(path, dict(basic, **{key:value}))
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, 'quality'):
                water_state.quality(self.dest, model, land)
        save(path, basic)
        try:
            before, health, receipts = water_state.quality(self.dest, model, land)
        except ValueError as exc:
            self.fail(f'valid quality counters rejected {exc}')
        self.assertEqual(health, basic)
        self.assertEqual(qa, before)
        self.assertEqual(receipts, {'assembly/qa.json':sha(renderer), 'diagnostics/health.json':sha(path)})

    def test_replacement_during_measurement_cannot_inflate_the_reference(self):
        self.stage()
        target = self.dest/'diagnostics/health.json'
        save(target, dict(load(target), no_nearby_anchor=1))
        quality = check.quality

        def swap(root, model, land):
            if root != self.parent:
                return quality(root, model, land)
            path = root/'diagnostics/health.json'
            before = path.read_bytes()
            try:
                save(path, dict(load(path), no_nearby_anchor=1))
                return quality(root, model, land)
            finally:
                path.write_bytes(before)

        with patch.object(check, 'quality', side_effect=swap):
            with self.assertRaisesRegex(ValueError, 'parent quality'):
                self.inspect()
        self.assertFalse(self.approved.exists())

    def test_bad_baseline_cannot_advance_to_a_water_transaction(self):
        self.stage()
        path = self.parent/'diagnostics/health.json'
        life = load(path)
        other = self.dest.with_name('second')
        save(path, dict(life, sha=sha(self.out/'Scene.blend')))
        with self.assertRaisesRegex(ValueError, 'quality'):
            water_review.run(self.parent, other, 'water')
        self.assertFalse((other/'surface.json').exists())
        self.assertFalse((other/'diagnostics/water_checked.json').exists())
        save(path, life)
        before = path.read_bytes()
        judge = water_state.quality

        def change(*args):
            try:
                path.write_bytes(before + b' ')
                return judge(*args)
            finally:
                path.write_bytes(before)

        with patch.object(water_state, 'quality', side_effect=change):
            with self.assertRaisesRegex(ValueError, 'quality'):
                water_review.run(self.parent, other, 'water')
        self.assertFalse((other/'surface.json').exists())

    def test_reopen_checks_both_footprints_for_both_change_directions(self):
        # A stem adds a keep-out beyond the original built footprint.
        base = self.f.out
        save(base/'inventory.json', [dict(cls='tree', center=[1.25, 1.25])])
        save(base/'coarse.json', dict(load(base/'coarse.json'), inventory=sha(base/'inventory.json')))
        self.stage()
        with patch.object(check, 'check_occupants', wraps=check.check_occupants) as occupants:
            self.inspect()
        occupants.assert_called_once()
        built, solid, add, retire = occupants.call_args.args
        np.testing.assert_array_equal(built, np.load(base/'built.npy'))
        self.assertTrue(solid[2, 2] and not built[2, 2])
        np.testing.assert_array_equal(solid, arrays(self.out/'water_evidence.npz')['solid'])
        np.testing.assert_array_equal(add, self.f.example.target)
        self.assertFalse(retire.any())
        self.assertEqual(self.reopen()[0]['added'], 24)

    def test_retirement_is_checked_on_the_nonempty_footprint(self):
        from test_water_pools import pools, project
        parts = pools(30)
        a, water, plane, grid, road, built = parts
        plane['z'] += np.arange(30)[:, None] * .05
        raw, refs = project(parts, side=True)
        active = raw['indices'] % 17 < 6
        raw['count'][active] = [8, 8, 0, 0, 0, 0, 8, 8, 0]
        raw['yes'][active] = 0
        base = self.f.out
        for key, value in dict(land=a, water=water, plane=plane, grid=grid,
                               materials=dict(direct=road, reason=road.astype('u1')),
                               semantic_votes=dict(scores=grid['vote'])).items():
            persist(base/(key+'.npz'), **value)
        np.save(base/'built.npy', built)
        rows = [dict(id=i, source='temporary', cells=180, level=h) for i,h in ((1, 0.), (2, .5))]
        save(base/'water.json', dict(bodies=rows, rejected=[], cells=360))
        record = self.f.example.record
        persist(record/'observation.npz', **raw)
        data = raw, refs, sha(record/'record.json')
        with patch.object(water_review, 'provenance', return_value=data):
            self.stage()
            with patch.object(check, 'check_occupants', wraps=check.check_occupants) as occupants:
                self.inspect()
        occupants.assert_called_once()
        expected = np.zeros((30, 17), bool)
        expected[:, :6] = True
        _, _, added, retired = occupants.call_args.args
        self.assertFalse(added.any())
        np.testing.assert_array_equal(retired, expected)
        np.testing.assert_array_equal(arrays(self.out/'land.npz')['src'] == 4, expected)
        self.assertEqual(self.reopen()[0]['returned_bed'], 180)

    def test_tire_and_tree_limits_follow_the_renderer_counts(self):
        self.stage()
        land = arrays(self.out/'land.npz')
        model = sha(self.out/'Scene.blend')
        path = self.dest/'diagnostics/health.json'
        renderer = self.out/'qa.json'
        qa = dict(load(renderer), objects=2, missing=1, tree_base_open_or_gt40=1,
                  contact={'a':[.2, -.2, .200001, None], 'b':[.25, -.201, -.199, 0.]})
        basic = dict(load(path), wheel_gt20cm=3, missing_contacts=1, tree_gt40cm=1)
        full = dict(basic, water=int((land['w'] > 0).sum()), no_nearby_anchor=1,
                    building_records=[dict(edge_cells=0), dict(edge_cells=1)])
        save(renderer, qa)
        save(path, full)
        try:
            self.assertEqual(water_state.quality(self.dest, model, land)[1], full)
        except ValueError as exc:
            self.fail(f'accepted renderer limits rejected {exc}')
        for case in [basic, dict(full, tree_gt40cm=0), dict(full, wheel_gt20cm=2),
                     dict(full, building_records=[dict(edge_cells=-1), dict(edge_cells=0)])]:
            with self.subTest(record=case), self.assertRaisesRegex(ValueError, 'quality'):
                save(path, case)
                water_state.quality(self.dest, model, land)
        save(renderer, dict(qa, missing=-1))
        save(path, dict(full, missing_contacts=-1))
        with self.assertRaisesRegex(ValueError, 'quality'):
            water_state.quality(self.dest, model, land)

    def test_final_road_check_keeps_a_disjoint_exhaustive_partition(self):
        self._check_road_partition(overlap=True)

    def test_final_road_check_rejects_a_missing_late_road(self):
        self._check_road_partition(overlap=False)

    def _check_road_partition(self, overlap):
        _, mat, road = self.f.parent()
        extra = np.roll(road, 5, axis=0)
        persist(self.f.out/'materials.npz', **dict(mat, direct=road | extra))
        self.stage()
        replay = check.replay

        def inconsistent(root, out, proof, delta, new, materials):
            result = replay(root, out, proof, delta, new, materials)
            delta['late_protection'][:] = wrong
            return result

        wrong = road | extra if overlap else np.zeros_like(road)
        with patch.object(check, 'replay', side_effect=inconsistent):
            with self.assertRaisesRegex(ValueError, 'changed road support'):
                self.inspect()
            self.assertFalse(self.approved.exists())
