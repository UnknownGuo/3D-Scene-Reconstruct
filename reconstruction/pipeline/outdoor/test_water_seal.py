"""Meet the original protection floor and sign exactly what was reopened."""
from copy import deepcopy
import shutil
import unittest
from unittest.mock import patch

import numpy as np
import shapely as sh

import check_water_review as checker
import coarse_reader
from coreio import load, save, sha
from observation import arrays, persist, Scene
from scene_pipeline import water_state
import test_water_binding as binding
import test_water_commit as commit
import test_water_survey as survey
from test_job_fixtures import semantic_job
import water_consensus as consensus
import water_review as review


class Inputs(unittest.TestCase):
    def use(self, case):
        self.addCleanup(case.doCleanups)
        case.setUp()
        return case

    def test_nonlocal_name_cannot_share_a_mask_stem(self):
        case = self.use(survey.Survey())
        name = 'nested/' + case.name
        data = load(case.root/'source.json')
        data['files'][0]['name'] = name
        from coreio import fingerprint
        save(case.root/'source.json', dict(data, digest=fingerprint(data['files'])))
        images = {name:case.images[case.name]}
        save(case.root/"dense_plan.json", dict(images=[name]))
        semantic_job(case.root, images, 16, 24)
        sub = case.depth.parent/'nested'
        sub.mkdir()
        case.depth.rename(sub/case.depth.name)
        depth = load(case.root/'depth.json')
        depth['frames'][0]['name'] = name
        with self.assertRaisesRegex(ValueError, 'invalid water camera name'):
            consensus._replay_frames(case.root, images, depth)

    def test_rechecking_views_when_the_survey_and_cameras_disappear(self):
        case = self.use(survey.Survey())
        scene = Scene(case.root, check=False)
        case.sparse.rename(case.root/'original')
        (case.root/'geometry/survey.json').unlink()
        with self.assertRaisesRegex(ValueError, 'missing projection calibration'):
            consensus.checked_depth(case.root, cameras=scene.fs)
        save(case.root/'undistorted.json', dict(images=case.images))
        with self.assertRaisesRegex(ValueError, 'stale camera'):
            consensus.projected(scene, np.ones((1, 2), int), np.zeros((1, 2)))

    def test_other_batch_must_also_match_at_preview(self):
        case = self.use(binding.BindingTests())
        other = case.root.with_name('copy')
        shutil.copytree(case.root, other)
        self.assertEqual(review.plan(other, 'rays')[0]['add'].sum(), 12)
        for folder in ('map', 'assembly'):
            path = other/folder/'water.json'
            path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError, 'sources changed'):
            review.plan(other, 'rays')


class Assembly(unittest.TestCase):
    def setUp(self):
        f = self.example = commit.CommitInputs()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.out = f.out
        self.root = f.root

    def parent(self):
        land, fact = (arrays(self.out/n) for n in ('land.npz', 'materials.npz'))
        road = np.zeros_like(fact['direct'])
        road[3:7, 15] = True
        land['cls'][road] = 2
        fact['direct'][road] = True
        fact['reason'][road] = 1
        persist(self.out/'land.npz', **land)
        persist(self.out/'materials.npz', **fact)
        original = load(self.out/'coarse.json')
        coarse = dict(original, whole={}, height=sha(self.out/'land.npz'),
                      water_inputs=water_state.materials_signature(fact))
        save(self.out/'coarse.json', coarse)
        return coarse, fact, road

    def plan(self):
        return review.plan(self.root, 'water', for_write=True)[0]

    def added(self):
        try:
            return self.plan()['add']
        except ValueError as exc:
            self.fail(f'legal late protection rejected: {exc}')

    def test_preexisting_height_record_cannot_be_silently_replaced(self):
        coarse, _, road = self.parent()
        np.testing.assert_array_equal(self.added(), self.example.target & ~road)
        for name in ('height', 'mesh_sha', 'inventory', 'water_inputs'):
            for bad in ('drop', 'replace'):
                corrupt = deepcopy(coarse)
                if bad == 'drop':
                    del corrupt[name]
                elif name == 'water_inputs':
                    corrupt[name]['version'] = True
                else:
                    corrupt[name] = 'different'
                save(self.out/'coarse.json', corrupt)
                with self.subTest(name=name, action=bad), self.assertRaisesRegex(ValueError, 'coarse'):
                    self.plan()
        save(self.out/'coarse.json', coarse)
        land = arrays(self.out/'land.npz')
        land['src'][self.example.target] = 4
        persist(self.out/'land.npz', **land)
        with self.assertRaisesRegex(ValueError, 'coarse height'):
            self.plan()

    def test_late_road_can_only_add_to_the_original(self):
        _, materials, road = self.parent()
        path = self.out/'materials.npz'
        extra = np.roll(road, 5, axis=0)
        persist(path, **dict(materials, direct=road|extra))
        np.testing.assert_array_equal(self.added(), self.example.target & ~(road|extra))
        persist(path, **dict(materials, direct=extra))
        with self.assertRaisesRegex(ValueError, 'road protection'):
            self.plan()
        for value in (extra.astype('u1'), road, materials['reason'].astype('i')):
            persist(path, **dict(materials, reason=value))
            with self.subTest(dtype=value.dtype), self.assertRaisesRegex(ValueError, 'material'):
                self.plan()

    def test_building_floor_allows_new_keepouts_but_no_holes(self):
        path = self.out/'built.npy'
        initial = np.load(path)
        box = sh.box(7.01, 1.01, 8.49, 4.99)
        book = self.out/'inventory.json'
        save(book, [dict(cls='building', polygon=sh.to_geojson(box))])
        save(self.out/'coarse.json', dict(load(self.out/'coarse.json'), inventory=sha(book)))
        protected = initial.copy()
        protected[2:10, 14:17] = True
        for y in (2, 10):
            keep = protected.copy()
            keep[y, 14:16] = True
            np.save(path, keep)
            np.testing.assert_array_equal(self.added(), self.example.target & ~keep)
        hole = protected.copy()
        hole[3, 14] = False
        for mask in (initial, np.roll(protected, 2, axis=0), hole, protected.astype('u1')):
            np.save(path, mask)
            with self.subTest(dtype=mask.dtype, total=mask.sum()), self.assertRaisesRegex(ValueError, 'building'):
                self.plan()

    def staged(self):
        # Only the assembly/observation inputs and renderer report are
        # synthetic. Perform the actual review, disk replay and signing.
        child = self.root.with_name('reviewed')
        for name in ('buildings', 'trees', 'vehicles', 'facades', 'vehicle_audit'):
            save(self.out/(name+'.json'), [])
        self.enterContext(patch.object(review, '_shared_survey', return_value={'site':'grid'}))
        self.enterContext(patch.object(checker, 'path_for', side_effect=lambda site, name:child.parent/name))
        for root in (self.root, child):
            if root == child:
                review.run(self.root, child, 'water')
                (child/'assembly/Scene.blend').write_bytes(b'child')
            digest = sha(root/'assembly/Scene.blend')
            save(root/'assembly/qa.json', dict(sha=digest, errors=[], summary={}, contact={},
                                             missing=0, tree_base_open_or_gt40=0))
            save(root/'diagnostics/health.json', dict(sha=digest, visible=0, wheel_gt20cm=0,
                 missing_contacts=0, tree_gt40cm=0, unresolved_water=0, no_nearby_anchor=0))
        return child

    def test_reopened_files_cannot_change_before_signing(self):
        child = self.staged()
        receipt = child/'diagnostics/water_checked.json'
        def inspect():
            checker.inspect(child.parent.name, self.root.name, child.name)

        for obj, method in ((checker, 'replay'), (review, 'artifacts')):
            method_fn = getattr(obj, method)
            def replace(*args, **kwargs):
                value = method_fn(*args, **kwargs)
                if path.name in ('land.npz', 'water.npz'):
                    shutil.copyfile(self.out/path.name, path)
                elif path.name == 'water_evidence.npz':
                    data = arrays(path)
                    data['add'][:] = False
                    persist(path, **data)
                else:
                    path.write_bytes(before+b' ')
                return value

            for name in ('water.npz', 'land.npz', 'materials.npz', 'water.json',
                         'water_evidence.npz', 'coarse.json', 'surface.json'):
                path = (child if name == 'surface.json' else child/'assembly')/name
                before = path.read_bytes()
                self.assertFalse(receipt.exists())
                with self.subTest(file=name, after=method), patch.object(obj, method, side_effect=replace):
                    try:
                        with self.assertRaisesRegex(ValueError, 'changed'):
                            inspect()
                        self.assertFalse(receipt.exists())
                    finally:
                        path.write_bytes(before)
                        receipt.unlink(missing_ok=True)
        inspect()
        proof, _ = coarse_reader.water_receipts(child, sha(child/'assembly/Scene.blend'))
        self.assertEqual(proof['added'], 24)

    def test_signed_inputs_include_the_coarse_parent_record(self):
        child = self.staged()
        proof = load(child/'surface.json')
        bound = proof['inputs']
        self.assertEqual(bound['version'], 2)
        self.assertEqual(bound['parent']['coarse.json'], sha(self.out/'coarse.json'))
        with self.assertRaisesRegex(ValueError, 'evidence'):
            review._verify_inputs(self.root, child/'assembly',
                                  dict(proof, inputs=dict(bound, version=2.0)))
        original = self.out/'coarse.json'
        saved = original.read_bytes()
        collect = review.artifacts

        def changed(out):
            value = collect(out)
            original.write_bytes(saved+b' ')
            return value

        with patch.object(review, 'artifacts', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'parent assembly'):
                checker.inspect(child.parent.name, self.root.name, child.name)
        self.assertFalse((child/'diagnostics/water_checked.json').exists())

    def test_proof_must_describe_a_real_assembly(self):
        marker = self.out/'pre_mesh.json'
        marker.touch()
        with self.assertRaisesRegex(ValueError, 'coarse height'):
            self.plan()
        (self.out/'coarse.json').unlink()
        with self.assertRaisesRegex(ValueError, 'missing coarse'):
            self.plan()

    def test_duplicate_field_names_do_not_select_the_last_payload(self):
        import warnings
        from zipfile import ZipFile
        path = self.out/'land.npz'
        with warnings.catch_warnings(), ZipFile(path, 'a') as archive:
            warnings.simplefilter('ignore', UserWarning)
            archive.writestr('w.npy', archive.read('w.npy'))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            water_state.read_layer(path)

    def test_material_approval_follows_the_exact_child(self):
        _, _, road = self.parent()
        child = self.staged()
        site = child.parent.name
        out = child/'assembly'
        receipt = out/'coarse.json'
        original = load(receipt)
        self.assertEqual(original['water_inputs'],
                         water_state.materials_signature(arrays(out/'materials.npz')))
        wrong = load(self.out/'coarse.json')['water_inputs']
        self.assertNotEqual(original['water_inputs'], wrong)
        save(receipt, dict(original, water_inputs=wrong))
        with self.assertRaisesRegex(ValueError, 'assembly changed'):
            checker.inspect(site, self.root.name, child.name)
        self.assertFalse((child/'diagnostics/water_checked.json').exists())
        save(receipt, original)
        checker.inspect(site, self.root.name, child.name)
        accepted, _ = coarse_reader.water_receipts(child, sha(out/'Scene.blend'))
        self.assertEqual(accepted['added'], 20)
        self.assertEqual(accepted['direct_preserved'], 4)
        np.testing.assert_array_equal(arrays(out/'water_evidence.npz')['add'],
                                      self.example.target & ~road)
