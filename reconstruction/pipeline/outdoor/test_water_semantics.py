"""A local V5 archive must not supersede the bound vote grid."""
import shutil
import unittest
from unittest.mock import patch

import numpy as np

import builders
import continuity
from coreio import load, save
from scene_pipeline.contracts import MAP_INPUTS
from scene_pipeline.lod1 import assembly
import test_lod1_modules
import test_water_survey
import water_consensus
import water_guard
import water_review


class GridVotes(unittest.TestCase):
    def setUp(self):
        self.sample = test_lod1_modules.AssemblyTests()
        self.addCleanup(self.sample.doCleanups)
        self.sample.setUp()
        self.sample.prepare_maps()
        self.scene = self.sample.scene
        self.root = self.scene.root
        self.out = self.sample.out
        self.inputs = assembly.map_inputs(self.scene)

    def archive(self, folder):
        folder.mkdir(exist_ok=True)
        per = np.zeros((*self.scene.shape, 7), 'i')
        per[5, 8, 6] = 12
        np.savez(folder/'evidence.npz', per=per)

    def test_both_workspaces_preflight_before_first_copy(self):
        for name in ('base', 'assembly'):
            folder = self.root/name
            self.archive(folder)
            path = folder/'evidence.npz'
            saved = path.read_bytes()
            for kind in ('archive', 'broken', 'directory'):
                with self.subTest(name=name, kind=kind):
                    if kind == 'broken':
                        path.unlink()
                        path.symlink_to(self.root/'absent')
                    if kind == 'directory':
                        path.unlink()
                        path.mkdir()
                    with self.assertRaisesRegex(ValueError, 'unbound V5'):
                        assembly._snapshot(self.scene, self.inputs)
                    if kind == 'archive':
                        self.assertEqual(path.read_bytes(), saved)
                    for target in ('base', 'assembly'):
                        self.assertFalse(any((self.root/target/n).exists() for n in MAP_INPUTS))
            path.rmdir()
        assembly._snapshot(self.scene, self.inputs)

    def test_shared_directory_and_linked_map_files_are_read_only(self):
        foreign = self.root/'original'
        foreign.mkdir()
        keep = foreign/'grid.npz'
        keep.write_bytes(b'original')
        self.out.symlink_to(foreign)
        with self.assertRaisesRegex(ValueError, 'linked map'):
            assembly._snapshot(self.scene, self.inputs)
        self.out.unlink()
        self.out.mkdir()
        (self.out/'plane.npz').symlink_to(keep)
        with self.assertRaisesRegex(ValueError, 'linked map'):
            assembly._snapshot(self.scene, self.inputs)
        self.assertEqual(keep.read_bytes(), b'original')
        self.assertFalse((self.root/'base').exists())

    def test_late_archive_between_copy_and_operator(self):
        copy = shutil.copyfile

        def late(source, target):
            copy(source, target)
            if target == self.out/MAP_INPUTS[-1]:
                self.archive(self.root/'base')

        with patch.object(shutil, 'copyfile', late):
            with self.assertRaisesRegex(ValueError, 'unbound V5'):
                assembly._snapshot(self.scene, self.inputs)

    def test_standalone_and_bound_operators_choose_their_own_sources(self):
        bound = builders.scope(self.scene, self.out)
        active = continuity.updated(self.scene, self.out)
        self.archive(self.out)
        for op in (bound, active):
            for part in ('terrain', 'ob', 'cars'):
                with self.subTest(operator=part):
                    with self.assertRaisesRegex(ValueError, 'unbound V5'):
                        getattr(op, part).legacy_evidence(self.out)
        self.assertTrue(builders.terrain.legacy_evidence(self.out))
        (self.out/'evidence.npz').unlink()
        self.assertFalse(builders.terrain.legacy_evidence(self.out))
        self.assertFalse(active.terrain.legacy_evidence(self.out))

    def test_the_operators_check_the_actual_archive_at_read_time(self):
        with patch.object(builders, 'materials', return_value=None):
            builders.build(self.scene, scope_fn=self.sample.scope)
        key = self.scene.key
        shape = self.scene.shape
        self.scene.geo = lambda name: (None, None, None, None, {})
        np.savez(self.out/'water.npz', w=np.zeros(shape), un=np.zeros(shape, bool),
                 level=np.full(shape, np.nan))
        save(self.out/'water.json', dict(bodies=[]))
        np.savez(self.out/'land.npz', r=np.zeros(shape))
        np.savez(self.out/'grid.npz', vote=np.zeros((*shape, 7)), num=np.full(shape, 12),
                 aux=np.zeros((*shape, 7), 'u1'))
        active = continuity.updated(self.scene, self.out)
        bound = builders.scope(self.scene, self.out)
        self.assertFalse(bound.ob.data(key)[2].any())
        self.archive(self.out)
        for read in (active.terrain.run, bound.terrain.run, bound.ob.data):
            with self.subTest(reader=read), self.assertRaisesRegex(ValueError, 'unbound V5'):
                read(key)
        # Simulate an archive appearing after the object read but before the
        # vehicle pass selects its own source.
        (self.out/'evidence.npz').unlink()

        def late(key):
            inputs = bound.ob.data(key)
            self.archive(self.out)
            return inputs

        with patch.dict(bound.cars.run.__globals__, data=late):
            with self.assertRaisesRegex(ValueError, 'unbound V5'):
                bound.cars.run(key)

    def test_projection_drivers_cover_the_assembly_input_selection(self):
        from coreio import X, sha
        drivers = water_consensus.drivers()
        for module in ('builders', 'continuity', 'scene_pipeline/lod1/assembly',
                       'scene_pipeline/lod1/v5', 'scene_pipeline/water_survey',
                       '../src/v5/core', '../src/v5/terrain', '../src/v5/objects', '../src/v5/cars'):
            self.assertEqual(drivers.get(module+'.py'), sha(X/(module+'.py')))

    def test_no_publication_if_the_evidence_changes_during_placement(self):
        def late(*args):
            self.archive(self.out)
        with patch.object(builders, 'materials', side_effect=late):
            with self.assertRaisesRegex(ValueError, 'unbound V5'):
                builders.build(self.scene, scope_fn=self.sample.scope)
        self.assertFalse((self.out/'pre_mesh.json').exists())

    def test_a_removed_archive_does_not_prove_an_old_assembly_used_grid_votes(self):
        with patch.object(builders, 'materials', return_value=None):
            builders.build(self.scene, scope_fn=self.sample.scope)
        path = self.out/'domain.json'
        domain = load(path)
        self.assertEqual(domain.get('terrain_votes'), 'grid.npz:vote/v1')
        water_review.check_assembly(self.root, for_write=True)
        old = dict(domain)
        old.pop('terrain_votes')
        save(path, old)
        water_review.check_assembly(self.root)
        with self.assertRaisesRegex(ValueError, 'assembly domain'):
            water_review.check_assembly(self.root, for_write=True)
        save(path, dict(domain, terrain_votes='per'))
        with self.assertRaisesRegex(ValueError, 'assembly domain'):
            water_review.check_assembly(self.root)
        save(path, domain)
        origin = self.scene.out/'domain.json'
        save(origin, dict(load(origin), terrain_votes=domain['terrain_votes']))
        with self.assertRaisesRegex(ValueError, 'map cannot declare'):
            water_review.check_assembly(self.root, for_write=True)

    def test_assembly_source_cannot_be_declared_by_the_vote_producer(self):
        save(self.scene.out/'domain.json', dict(terrain_votes='grid.npz:vote/v1'))
        with patch.object(builders, 'materials', return_value=None):
            with self.assertRaisesRegex(ValueError, 'map cannot declare'):
                builders.build(self.scene, scope_fn=self.sample.scope)

    def test_reject_at_screen_projection_and_reopen(self):
        survey = test_water_survey.Survey()
        self.addCleanup(survey.doCleanups)
        survey.setUp()
        survey.dry_map()
        root = survey.root
        clean = water_consensus.projection_binding(root)
        for name in ('base', 'assembly'):
            folder = root/name
            self.archive(folder)
            for func, args in (
                    (water_guard.operate, (root, self.root)),
                    (continuity.development, (root, self.root)),
                    (water_consensus.projection_binding, (root,)),
                    (water_review.parent_inputs, (root, 'original')),
                    (water_review.artifacts, (root/'assembly',))):
                with self.subTest(folder=name, operation=func.__name__):
                    with self.assertRaisesRegex(ValueError, 'unbound V5'):
                        try:
                            func(*args)
                        except OSError as exc:
                            self.fail(f'wrong read before checking evidence: {exc}')
            (folder/'evidence.npz').unlink()
        self.assertEqual(water_consensus.projection_binding(root), clean)
