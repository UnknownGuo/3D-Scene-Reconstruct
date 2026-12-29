"""A vote-domain record must describe the surface that will grant W2 rights."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import builders
import continuity
from coreio import load, save, sha
from observation import arrays, persist
from scene_pipeline.lod1 import assembly
from scene_pipeline import water_state
import test_lod1_modules
import test_water_commit
import water_guard
import water_review


class SurfaceProof(unittest.TestCase):
    def setUp(self):
        case = self.case = test_lod1_modules.AssemblyTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.prepare_maps()
        self.root = case.scene.root
        self.out = case.out
        self.out.mkdir()
        self.marker = self.out/'domain.json'
        save(self.out/'vehicle_audit.json', dict(new=False))
        (self.out/'Scene.blend').write_bytes(b'synthetic')
        self.enterContext(patch.object(builders, 'materials', return_value=None))

    def build(self):
        builders.build(self.case.scene, scope_fn=self.case.scope)

    def test_a_sibling_declaration_cannot_authorize_a_different_measured_surface(self):
        self.build()
        water_review.check_assembly(self.root, for_write=True)
        path = self.out/'land.npz'
        original = path.read_bytes()
        domain = load(self.marker)
        self.assertIn('terrain_land', domain)
        self.assertEqual(domain['terrain_land']['height'], sha(path))
        for source in (3, 4):
            old = arrays(path)
            old['src'][6, 8] = source
            if source == 4:
                old['a'][6, 8] = np.nan
            persist(path, **old)
            builders.floor_test(self.case.scene, self.out)
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, 'assembly domain'):
                water_review.check_assembly(self.root, for_write=True)
            path.write_bytes(original)
        missing = dict(domain)
        del missing['terrain_land']
        save(self.marker, missing)
        water_review.check_assembly(self.root)
        with self.assertRaisesRegex(ValueError, 'assembly domain'):
            water_review.check_assembly(self.root, for_write=True)
        save(self.marker, domain)
        save(self.out/'vehicle_audit.json', dict(new=True))
        with self.assertRaisesRegex(ValueError, 'assembly domain'):
            water_review.check_assembly(self.root, for_write=True)

    def test_material_observations_bind_but_a_late_veto_can_be_added(self):
        def votes(scene, land, grid):
            old = np.zeros_like(land['src'], bool)
            old[6, 8] = True
            land['cls'][old] = 2
            persist(self.out/'land.npz', **land)
            persist(self.out/'materials.npz', direct=old, reason=old.astype('u1'))
            save(self.out/'materials.json', dict(road_direct=1))

        with patch.object(builders, 'materials', side_effect=votes):
            self.build()
        water_review.check_assembly(self.root, for_write=True)
        material = self.out/'materials.npz'
        layers = arrays(material)
        self.assertEqual(load(self.marker)['terrain_land']['roads'],
                         water_state.materials_signature(layers))
        layers['direct'][8, 9] = True
        persist(material, **layers)
        water_review.check_assembly(self.root, for_write=True)
        layers['reason'][6, 8] = 0
        persist(material, **layers)
        with self.assertRaisesRegex(ValueError, 'assembly domain'):
            water_review.check_assembly(self.root, for_write=True)
        with self.assertRaisesRegex(ValueError, 'assembly terrain'):
            water_state.terrain_result(self.out, 'different')

    def test_failed_publication_does_not_claim_the_measured_surface(self):
        def change(*args):
            path = self.out/'land.npz'
            data = arrays(path)
            data['src'][2, 3] = 3
            persist(path, **data)

        for func in ('assign_materials', 'reseat_vehicles'):
            with self.subTest(func=func), patch.object(assembly, func, side_effect=change):
                with self.assertRaisesRegex(ValueError, 'assembly'):
                    self.build()
                self.assertNotIn('terrain_votes', load(self.marker))
                self.assertNotIn('terrain_land', load(self.marker))

    def variant(self, parent, *, applied):
        node = Path(self.enterContext(TemporaryDirectory(dir=parent.parent))).resolve()
        (node/'map').symlink_to(parent/'map')
        base, out = parent/'assembly', node/'assembly'
        data = dict(parent=parent.name, applied=applied, old_scene=sha(base/'Scene.blend'))
        if applied:
            shutil.copytree(base, out)
            changed = arrays(out/'land.npz')
            flag = np.zeros_like(changed['src'], bool)
            flag[4, 5] = True
            changed['src'][flag] = 4
            changed['a'][flag] = np.nan
            persist(out/'land.npz', **changed)
            persist(out/'section_evidence.npz', demoted=flag)
            save(out/'vehicle_audit.json', dict(parent=load(base/'vehicle_audit.json')))
            data.update(ground=sha(out/'land.npz'), demotion_map=sha(out/'section_evidence.npz'))
        else:
            out.symlink_to(base)
        save(node/'structure.json', data)
        return node

    def test_documented_revision_and_shared_child_keep_the_original_binding(self):
        self.build()
        original = load(self.marker)['terrain_land']
        changed = self.variant(self.root, applied=True)
        shared = self.variant(changed, applied=False)
        water_review.check_assembly(shared, for_write=True)
        height = sha(shared/'assembly/land.npz')
        self.assertNotEqual(original['height'], height)
        result, trail = water_state.terrain_source(shared, height)
        self.assertEqual(result, original)
        self.assertEqual(trail, {d.name:sha(d/'structure.json') for d in (shared, changed)})
        path = changed/'structure.json'
        old = load(path)
        for key in ('ground', 'demotion_map', 'old_scene', 'applied', 'parent'):
            save(path, dict(old, **{key:'..' if key == 'parent' else 'replaced'}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'assembly'):
                water_review.check_assembly(shared, for_write=True)
        save(path, old)
        (changed/'assembly/domain.json').write_bytes(self.marker.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError, 'assembly input'):
            water_review.check_assembly(shared, for_write=True)

    def test_revision_cannot_skip_a_direct_map_hop(self):
        self.build()
        first = self.variant(self.root, applied=False)
        second = self.variant(first, applied=False)
        water_review.check_assembly(second, for_write=True)
        for item, reason in (('map', 'assembly input'), ('assembly', 'shared output')):
            path = second/item
            path.unlink()
            path.symlink_to(self.root/item)
            self.assertTrue(path.samefile(first/item))
            with self.subTest(item=item), self.assertRaisesRegex(ValueError, reason):
                water_review.check_assembly(second, for_write=True)
            path.unlink()
            path.symlink_to(first/item)

    def test_the_output_check_precedes_copying_a_continuous_or_screened_batch(self):
        dest = self.root/'target'
        path = dest/'assembly/evidence.npz'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'archive')
        for action in (water_guard.operate, continuity.development):
            with self.subTest(entry=action.__name__), self.assertRaisesRegex(ValueError, 'unbound V5'):
                try:
                    action(self.root, dest)
                except OSError as exc:
                    self.fail(f'read before target check: {exc}')
            self.assertEqual(set(dest.iterdir()), {path.parent})
            self.assertEqual(set(path.parent.iterdir()), {path})
            self.assertEqual(path.read_bytes(), b'archive')

    def test_late_child_evidence_is_not_published(self):
        case = test_water_commit.CommitInputs()
        self.addCleanup(case.doCleanups)
        case.setUp()
        child = case.root.parent/'out'

        def inject(root, dest):
            save(dest/'base/evidence.npz', {})

        with patch.object(water_review, 'input_links', side_effect=inject):
            with self.assertRaisesRegex(ValueError, 'unbound V5'):
                water_review.run(case.root, child, 'water')
        self.assertTrue((child/'assembly/water_evidence.npz').is_file())
        self.assertFalse((child/'surface.json').exists())
        self.assertFalse((child/'diagnostics/water_checked.json').exists())


class Standalone(unittest.TestCase):
    def test_legacy_terrain_objects_and_car_operators_still_consume_the_archive(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        shape = (18, 36)
        known = np.ones(shape, bool)
        z = np.zeros(shape)
        scores = np.zeros((*shape, 7))
        persist(root/'grid.npz', num=known*12, vote=scores, aux=scores, f=np.stack([z]*3),
                rgb=np.zeros((*shape, 3)))
        persist(root/'plane.npz', z=z, grade=z, good=known, e=known, v=scores,
                zl=z, aux=scores, rgb=np.zeros((*shape, 3)))
        persist(root/'water.npz', w=known*0, un=~known, level=np.full(shape, np.nan))
        save(root/'water.json', dict(bodies=[]))
        save(root/'assets/vehicles/library.json', dict(choices={}))
        np.save(root/'built.npy', ~known)
        Image.new('RGB', shape[::-1]).save(root/'entities.png')

        args = dict(folder=lambda s:root, rect=lambda s:(0, 18, 0, 9))
        land = builders.clone(builders.terrain, **args)
        obj = builders.clone(builders.objects, **args)
        cars = builders.clone(builders.cars, **args, data=obj.data, P=root,
                              geo=lambda s:(None, None, None, None, {}))
        archive = root/'evidence.npz'
        for channel, expected in ((None, 1), (3, 3), (6, 4), (None, 1)):
            if channel:
                per = np.zeros_like(scores, dtype=int)
                per[7, 24, channel] = 12
                persist(archive, per=per)
            elif archive.exists():
                archive.unlink()
            with self.subTest(channel=channel):
                land.run('flat')
                _, measured, materials = obj.data('flat')
                self.assertEqual(measured['src'][7, 24], expected)
                np.testing.assert_array_equal(materials[7, 24, [3, 6]], [channel == 3, channel == 6])
                cars.run('flat')
                self.assertIs(load(root/'vehicle_audit.json')['new'], bool(channel))
