"""Water decisions must preserve the measured parent of each actual grade revision."""
import shutil
import unittest
from unittest.mock import patch

import numpy as np

import check_water_review as check
from coreio import X, load, save, sha
from observation import arrays, persist
from scene_pipeline import water_state
import test_building_modules
import test_water_commit
import water_consensus
import water_review as review


def source(out):
    result = dict(version=1)
    for name in ('land.npz', 'plane.npz', 'grid.npz', 'materials.npz'):
        if (out/name).is_file():
            result[name] = sha(out/name)
    return result


class Revisions(unittest.TestCase):
    def setUp(self):
        case = self.case = test_water_commit.CommitInputs()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.root, self.out = case.root, case.out
        self.blank = arrays(self.out/'materials.npz')
        save(self.out/'coarse.json', dict(
            load(self.out/'coarse.json'), height=sha(self.out/'land.npz'),
            water_inputs=water_state.materials_signature(self.blank)))
        self.zero = np.zeros_like(self.blank['direct'])

    def limit(self, node, row):
        mask = self.zero.copy()
        mask[row, 15] = True
        persist(node/'assembly/materials.npz', **dict(self.blank, direct=mask))
        return mask

    def build(self, parent, name, *, shared=False):
        node = self.root.parent/name
        node.mkdir()
        (node/'map').symlink_to(parent/'map')
        a, b = parent/'assembly', node/'assembly'
        payload = dict(parent=parent.name, applied=not shared, old_scene=sha(a/'Scene.blend'))
        if shared:
            b.symlink_to(a)
        else:
            shutil.copytree(a, b)
            persist(b/'materials.npz', **self.blank)
            persist(b/'section_evidence.npz', changes=self.zero)
            payload.update(assembly=dict(water_parent=source(a)),
                           ground=sha(b/'land.npz'), demotion_map=sha(b/'section_evidence.npz'))
        save(node/'structure.json', payload)
        return node

    def test_union_across_two_revisions_retains_the_physical_witnesses(self):
        prior = self.limit(self.root, 3)
        a = self.build(self.root, 'a')
        middle = self.limit(a, 5)
        b = self.build(a, 'b')
        current = self.limit(b, 7)
        shared = self.build(b, 'shared', shared=True)
        for node, expected, local in (
                (self.root, prior, prior), (a, prior | middle, middle),
                (b, prior | middle | current, current), (shared, prior | middle | current, current)):
            with self.subTest(node=node.name):
                delta, rows, _, parts, _ = review.plan(node, 'water', for_write=True)
                np.testing.assert_array_equal(delta['add'], self.case.target & ~expected)
                np.testing.assert_array_equal(delta['late_protection'], expected)
                np.testing.assert_array_equal(delta['direct'], self.zero)
                np.testing.assert_array_equal(parts[-1]['direct'], self.zero)
                self.assertEqual(rows[0]['late_protection'], int(expected.sum()))
                self.assertEqual(rows[0]['retained_direct'], 0)
                old = local.copy()
                np.testing.assert_array_equal(check.road_history(node, old), expected)
                np.testing.assert_array_equal(old, local)

    def test_restoring_parent_does_not_rewrite_a_revision_input(self):
        child = self.build(self.root, 'changed')
        file = child/'structure.json'
        initial = load(file)
        marker = initial['assembly']['water_parent']
        for key in marker:
            wrong = dict(marker)
            wrong[key] = True if key == 'version' else 'old'
            save(file, dict(initial, assembly=dict(water_parent=wrong)))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'revision input'):
                review.plan(child, 'water', for_write=True)
        for partial in ({}, dict(assembly={}), dict(assembly=[]), dict(assembly=None)):
            record = initial.copy()
            del record['assembly']
            save(file, dict(record, **partial))
            with self.subTest(fields=list(partial)):
                try:
                    with self.assertRaisesRegex(ValueError, 'revision input'):
                        review.plan(child, 'water', for_write=True)
                except (AttributeError, TypeError) as exc:
                    self.fail(f'untyped revision details passed validation: {exc}')
        save(file, initial)
        self.assertEqual(review.plan(child, 'water', for_write=True)[0]['add'].sum(), 24)
        for layer in ('plane.npz', 'grid.npz'):
            changed = child/'assembly'/layer
            saved = changed.read_bytes()
            changed.write_bytes(saved+b' ')
            with self.subTest(layer=layer), self.assertRaisesRegex(ValueError, 'revision layer'):
                review.plan(child, 'water', for_write=True)
            changed.write_bytes(saved)
        self.limit(self.root, 3)
        with self.assertRaisesRegex(ValueError, 'revision input'):
            review.parent_inputs(child, 'water')

    def test_malformed_revision_records_cannot_be_read_as_maps(self):
        child = self.build(self.root, 'changed')
        for bad in (None, [], True):
            save(child/'structure.json', bad)
            with self.subTest(value=bad):
                try:
                    with self.assertRaisesRegex(ValueError, 'revision record'):
                        review.plan(child, 'water', for_write=True)
                except (AttributeError, TypeError) as exc:
                    self.fail(f'untyped structure record passed validation: {exc}')

    def test_prior_veto_needs_the_same_grid_and_boolean_type(self):
        for k, bad in enumerate((self.zero[:1], self.zero.astype('u1'))):
            persist(self.out/'materials.npz', **dict(self.blank, direct=bad))
            node = self.build(self.root, 'revision'+str(k))
            try:
                with self.assertRaisesRegex(ValueError, 'protection layout'):
                    review.plan(node, 'water', for_write=True)
                with self.assertRaisesRegex(ValueError, 'former road'):
                    check.road_history(node, self.zero)
            except (IndexError, TypeError) as exc:
                self.fail(f'invalid material reached array operations: {exc}')

    def test_revision_consumes_the_bytes_it_records(self):
        target = self.root/'work'
        target.mkdir()
        for key in ('plane.npz', 'grid.npz'):
            shutil.copyfile(self.out/key, target/key)
        self.limit(self.root, 4)
        expected = source(self.out)
        good = self.out/'land.npz'
        data = arrays(good)
        saved = good.read_bytes()
        read = water_state.read_layer

        def swap(file):
            result = read(file)
            if file == good:
                persist(good, **dict(data, src=np.full_like(data['src'], 4)))
            return result

        with patch.object(water_state, 'read_layer', side_effect=swap):
            try:
                values, consumed = water_state.revision_layers(self.out, target)
            except ValueError as exc:
                self.fail(f'later bytes replaced the successfully read input: {exc}')
        np.testing.assert_array_equal(values[2]['src'], data['src'])
        self.assertNotEqual(sha(good), expected['land.npz'])
        self.assertEqual(consumed, expected)
        with self.assertRaisesRegex(ValueError, 'coarse height'):
            water_state.revision_layers(self.out, target)
        good.write_bytes(saved)
        for key in ('plane.npz', 'grid.npz'):
            copy = target/key
            copy.write_bytes(b'different')
            with self.subTest(layer=key), self.assertRaisesRegex(ValueError, 'revision input'):
                water_state.revision_layers(self.out, target)
            shutil.copyfile(self.out/key, copy)

    def test_native_rebuild_records_only_inputs_it_actually_had(self):
        case = test_building_modules.BuildingStage()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.prepare_assembly()
        expected = source(case.parent)
        test_building_modules.stage.run(case.root, case.dest)
        self.assertEqual(load(case.dest/'structure.json')['assembly'].get('water_parent'), expected)
        self.assertNotEqual(sha(case.dest/'assembly/land.npz'), expected['land.npz'])
        drivers = water_consensus.drivers()
        for key in ('scene_pipeline/buildings/assembly.py', 'scene_pipeline/layers.py'):
            self.assertEqual(drivers.get(key), sha(X/key))
