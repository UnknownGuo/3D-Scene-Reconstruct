"""Project a registered camera, a foreground pixel and a clear pixel on disk."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np

from coreio import fingerprint, load, save, sha
from observation import Scene
from scene_pipeline import water_survey
from scene_pipeline.calibration import calibration, dense_sources, fusion_selection, publish_fusion
from test_job_fixtures import depth_job, semantic_job
import water_consensus as consensus


class Survey(unittest.TestCase):
    name = 'view.jpg'

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name).resolve()
        mvs = root/'mvs'
        self.sparse = mvs/'sparse'
        self.sparse.mkdir(parents=True)
        (self.sparse/'cameras.txt').write_text('1 PINHOLE 24 16 40 40 12 8\n')
        (self.sparse/'points3D.txt').touch()
        self.pose(-.25)
        self.images = {self.name:fingerprint(self.name)}
        self.register()
        files = [dict(name=self.name, role='model')]
        save(root/'source.json', dict(files=files, digest=fingerprint(files), key=root.parent.name,
                                      origin='metre'))
        save(root/'alignment.json', dict(projection='metre', source=fingerprint(files)))
        save(root/'geometry/extent.json', dict(bounds=[0, 1, 0, .5], metric='metre',
                                              shape=[1, 2], spacing=.5, points=1, excluded=0))
        save(root/'dense_plan.json', dict(images=[self.name], source=fingerprint(files),
                                           alignment=sha(root/'alignment.json')))
        semantic_job(root, self.images, 16, 24)
        self.depth = mvs/'stereo/depth_maps'/(self.name+'.geometric.bin')
        self.depth.parent.mkdir(parents=True)
        (mvs/'fused.ply').write_bytes(b'test')
        (mvs/'stereo/fusion.cfg').write_text(self.name+'\n')
        self.write_depth()
        self.fuse()
        # Only the input binding reads these bytes, no map is being signed.
        (root/'map').mkdir()
        for key in ('plane.npz', 'water.npz', 'water.json', 'grid.npz'):
            (root/'map'/key).touch()
        (root/'map/semantic_votes.npz').touch()
        save(root/'map/evidence.json', dict(binding=sha(root/'semantic.json'), frames=1))
        np.savez(root/'map/grid.npz', num=np.array([[0, 1]], 'i'), agree=np.ones((1, 2), 'u2'))
        save(root/'map/domain.json', dict(extent=[0, 1, 0, .5], total=2, views=[self.name],
                                          grid=sha(root/'map/grid.npz'), plane=sha(root/'map/plane.npz')))
        self.grid()

    def grid(self, shape=(1, 2)):
        root = self.root
        flag = np.ones(shape, bool)
        num = np.zeros(shape, 'i')
        num[0, 1] = 1
        height = np.zeros(flag.shape, 'f')
        data = dict(good=flag, e=flag, num=num, cnt=flag.astype('u2'),
                    agree=flag.astype('u2'), grade=height, z=height,
                    rgb=np.zeros((*shape, 3), 'u1'))
        path = root/'geometry/cloud.npz'
        np.savez(path, **data)
        record = dict(water_survey.summary(data, 1), inputs=water_survey.inputs(root), cloud=sha(path))
        save(root/'geometry/survey.json', record)
        domain = root/'map/domain.json'
        save(domain, dict(load(domain), survey=water_survey.vote_source(root, fingerprint(record))))

    def fuse(self, points=1):
        model = self.root/'mvs'
        publish_fusion(self.root, params=sha(self.root/'dense_plan.json'), inputs=dense_sources(self.root),
                       execution=dict(exit=0), points=points, cloud=sha(model/'fused.ply'),
                       selection=fusion_selection(model, [self.name]))

    def pose(self, y):
        (self.sparse/'images.txt').write_text(f'1 0 1 0 0 -0.5 {y} 10 1 {self.name}\n\n')

    def register(self):
        save(self.root/'undistorted.json', dict(images=self.images, calibration=calibration(self.root/'mvs')))

    def write_depth(self, header=b'24&16&1&', size=(24, 16)):
        payload = np.full((16, 24), 10., '<f4')
        payload[6, 11] = 7.
        self.depth.write_bytes(header + payload.tobytes())
        row = dict(name=self.name, z_sha=sha(self.depth))
        if size is not None:
            row['size'] = size
        save(self.root/'depth.json', dict(frames=[row], execution=depth_job(self.root)))

    def read(self):
        scene = Scene(self.root, check=False)
        return consensus.projected(scene, np.ones((1, 2), int), np.zeros((1, 2)))[0]

    def test_moved_camera_requires_new_calibration(self):
        before = consensus.projection_binding(self.root)
        np.testing.assert_array_equal(self.read()['count'][:, 8], [1, 0])
        self.pose(0.)
        for op in (lambda:consensus.projection_binding(self.root), self.read):
            with self.assertRaisesRegex(ValueError, 'calibration'):
                op()
        self.register()
        self.fuse()
        self.grid()
        self.assertNotEqual(consensus.projection_binding(self.root), before)
        np.testing.assert_array_equal(self.read()['count'][:, 8], [0, 0])
        save(self.root/'undistorted.json', dict(images=self.images))
        with self.assertRaisesRegex(ValueError, 'calibration'):
            consensus.projection_binding(self.root)

    def test_same_pixel_count_cannot_change_depth_stride(self):
        self.write_depth(header=b'48&8&1&')
        self.fuse()
        self.grid()
        with self.assertRaisesRegex(ValueError, 'depth map'):
            self.read()
        for size in [None, (48, 8), (24., 16)]:
            self.write_depth(size=size)
            self.fuse()
            self.grid()
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, 'depth ledger'):
                self.read()

    def test_grid_and_plan_must_describe_the_same_survey(self):
        save(self.root/'geometry/extent.json', dict(bounds=[0, .5, 0, 1]))
        with self.assertRaisesRegex(ValueError, 'extent'):
            self.read()
        path = self.root/'dense_plan.json'
        original = load(path)
        for field, value in [('images', []), ('alignment', 'other'), ('source', 'other')]:
            save(path, dict(original, **{field:value}))
            self.write_depth()
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'survey plan'):
                consensus.projection_binding(self.root)
        save(path, original)
        save(self.root/'source.json', dict(files=[], digest=original['source']))
        self.write_depth()
        self.fuse()
        with self.assertRaisesRegex(ValueError, 'survey plan'):
            consensus.projection_binding(self.root)

    def test_map_anchors_projection_origin_even_if_shape_does_not_change(self):
        initial = consensus.projection_binding(self.root)
        path = self.root/'geometry/extent.json'
        extent = load(path)
        moved = [0, 1, .5, 1]
        for change in (dict(bounds=moved), dict(spacing=1.), dict(shape=[2, 1]),
                       dict(shape=[1., 2]), dict(metric='another survey')):
            save(path, dict(extent, **change))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'extent'):
                consensus.projection_binding(self.root)
        save(path, dict(extent, bounds=moved))
        with self.assertRaisesRegex(ValueError, 'extent'):
            self.read()
        document = self.root/'map/domain.json'
        save(document, dict(load(document), extent=moved))
        with self.assertRaisesRegex(ValueError, 'survey'):
            consensus.projection_binding(self.root)
        self.grid()
        after = consensus.projection_binding(self.root)
        self.assertNotEqual(initial['map/domain.json'], after['map/domain.json'])
        np.testing.assert_array_equal(self.read()['count'][:, 8], [0, 0])

    def test_grid_view_and_model_ledgers_are_independent(self):
        d = self.root/'map/domain.json'
        before = load(d)
        for key, value in [('grid', 'other'), ('plane', 'other'), ('views', []), ('total', 1)]:
            save(d, dict(before, **{key:value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                consensus.projection_binding(self.root)
        d.unlink()
        with self.assertRaisesRegex(ValueError, 'missing water map'):
            consensus.projection_binding(self.root)
        save(d, before)
        path = self.root/'source.json'
        source = load(path)
        save(path, dict(source, key='foreign'))
        with self.assertRaisesRegex(ValueError, 'reference'):
            consensus.projection_binding(self.root)
        for files in ([dict(name=self.name, role='check')],
                      source['files'] + [dict(name=self.name, role='check')]):
            digest = fingerprint(files)
            save(path, dict(source, files=files, digest=digest))
            alignment = self.root/'alignment.json'
            save(alignment, dict(load(alignment), source=digest))
            plan = self.root/'dense_plan.json'
            save(plan, dict(load(plan), alignment=sha(alignment), source=digest))
            self.write_depth()
            self.fuse()
            with self.assertRaisesRegex(ValueError, 'modelling frames'):
                consensus.projection_binding(self.root)

    def test_receipts_from_different_fusions_do_not_mix(self):
        before = consensus.projection_binding(self.root)
        path = self.root/'fusion.json'
        first = load(path)
        for field, value in [('execution', dict(exit=1)), ('inputs', {}), ('params', 'old')]:
            save(path, dict(first, **{field:value}))
            with self.subTest(field=field), self.assertRaises(ValueError):
                consensus.projection_binding(self.root)
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'missing water fusion'):
            consensus.projection_binding(self.root)
        save(path, first)
        data = bytearray(self.depth.read_bytes())
        data[-4:] = np.array([7], '<f4').tobytes()
        self.depth.write_bytes(data)
        depth = load(self.root/'depth.json')
        depth['frames'][0]['z_sha'] = sha(self.depth)
        save(self.root/'depth.json', depth)
        for op in (self.read, lambda:consensus.projection_binding(self.root)):
            with self.assertRaisesRegex(ValueError, 'dense sources'):
                op()
        self.fuse()
        with self.assertRaisesRegex(ValueError, 'survey'):
            consensus.projection_binding(self.root)
        self.grid()
        after = consensus.projection_binding(self.root)
        self.assertNotEqual(before['fusion.json'], after['fusion.json'])
        self.pose(0.)
        self.register()
        with self.assertRaisesRegex(ValueError, 'dense sources'):
            self.read()
        self.fuse()
        self.grid()
        np.testing.assert_array_equal(self.read()['count'][:, 8], [0, 0])

    def test_unchanged_plane_cannot_hide_another_assembly_origin(self):
        import shutil
        import water_review as review
        base = self.root/'assembly'
        shutil.copytree(self.root/'map', base)
        path = base/'domain.json'
        domain = load(path)
        review.check_assembly(self.root)
        for field, value in [('plane', 'different'), ('grid', 'other'), ('views', []),
                             ('extent', [1, 2, 0, .5])]:
            save(path, dict(domain, **{field:value}))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'assembly domain'):
                review.check_assembly(self.root)
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'missing assembly domain'):
            review.check_assembly(self.root)

    def test_domain_change_expires_surface_artifacts(self):
        import shutil
        import water_review as review
        base = self.root/'assembly'
        shutil.copytree(self.root/'map', base)
        for name in ('land.npz', 'materials.npz', 'water_evidence.npz'):
            (base/name).touch()
        before = review.artifacts(base)
        for name in ('assembly/domain.json', 'geometry/extent.json', 'map/domain.json', 'fusion.json',
                     'map/evidence.json', 'map/semantic_votes.npz', 'assembly/evidence.json',
                     'assembly/semantic_votes.npz'):
            path = self.root/name
            original = path.read_bytes()
            path.write_bytes(original+b' ')
            with self.subTest(name=name):
                self.assertNotEqual(before, review.artifacts(base))
            path.write_bytes(original)

    def test_projection_footprint_must_fit_the_registered_domain(self):
        scene = Scene(self.root, check=False)
        with self.assertRaisesRegex(ValueError, 'extent'):
            consensus.projected(scene, np.ones((2, 1), int), np.zeros((2, 1)))
        alignment = self.root/'alignment.json'
        plan = self.root/'dense_plan.json'
        for change in (dict(projection='different'), dict(source='other')):
            save(alignment, dict(projection=change.get('projection', 'metre'),
                                 source=change.get('source', load(self.root/'source.json')['digest'])))
            save(plan, dict(load(plan), alignment=sha(alignment)))
            self.write_depth()
            self.fuse()
            with self.assertRaisesRegex(ValueError, 'reference'):
                consensus.projection_binding(self.root)

    def test_count_includes_cropped_points_and_excludes_no_other_cells(self):
        path = self.root/'geometry/extent.json'
        before = load(path)
        for changes in (dict(points=2, excluded=1), dict(excluded=1), dict(excluded=False),
                        dict(points=True), dict(excluded=-1)):
            save(path, dict(before, **changes))
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'point count'):
                consensus.projection_binding(self.root)
        save(path, before)
        domain = self.root/'map/domain.json'
        grid = self.root/'map/grid.npz'
        np.savez(grid, num=np.array([[0, 1]], 'i8'), agree=np.ones((1, 2), 'u2'))
        save(domain, dict(load(domain), grid=sha(grid)))
        consensus.projection_binding(self.root)
        for values in (np.array([[0, 0]], 'i'), np.array([[2, -1]], 'i'), np.array([[0., 1.]]),
                       np.array([[0], [1]], 'i'), None):
            np.savez(grid, agree=np.ones((1, 2), 'u2'), **({} if values is None else {'num':values}))
            save(domain, dict(load(domain), grid=sha(grid)))
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, 'count' if values is not None and not values.any() else 'density'):
                consensus.projection_binding(self.root)

    def test_new_classification_requires_new_vote_evidence(self):
        import shutil
        import water_review as review
        path = self.root/'map/evidence.json'
        record = load(path)
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'missing water vote'):
            consensus.projection_binding(self.root)
        for changes in (dict(binding='different'), dict(frames=2), dict(frames=True)):
            save(path, dict(record, **changes))
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'vote source'):
                consensus.projection_binding(self.root)
        save(path, record)
        first = consensus.projection_binding(self.root)
        save(self.root/'semantic.json', dict(load(self.root/'semantic.json'), batch='other'))
        with self.assertRaisesRegex(ValueError, 'vote source'):
            self.read()
        save(path, dict(record, binding=sha(self.root/'semantic.json')))
        with self.assertRaisesRegex(ValueError, 'survey'):
            consensus.projection_binding(self.root)
        self.grid()
        after = consensus.projection_binding(self.root)
        self.assertNotEqual(first['map/evidence.json'], after['map/evidence.json'])
        out = self.root/'assembly'
        shutil.copytree(self.root/'map', out)
        for key in ('evidence.json', 'semantic_votes.npz'):
            data = (out/key).read_bytes()
            (out/key).write_bytes(data+b' ')
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'assembly changed'):
                review.check_assembly(self.root)
            (out/key).write_bytes(data)
        review.check_assembly(self.root)

    def child(self):
        from scene_pipeline.buildings.handoff import SHARED_INPUTS, input_links
        import shutil
        directory = TemporaryDirectory(dir=self.root.parent)
        self.addCleanup(directory.cleanup)
        child = Path(directory.name)
        base = self.root/'assembly'
        shutil.copytree(self.root/'map', base)
        for name in ('land.npz', 'materials.npz', 'water_evidence.npz', 'Scene.blend'):
            (base/name).touch()
        for name in SHARED_INPUTS:
            if not (self.root/name).exists():
                (self.root/name).touch()
        (self.root/'mvs/images').mkdir()
        save(base/'qa.json', dict(errors=[], sha=sha(base/'Scene.blend')))
        input_links(self.root, child)
        shutil.copytree(base, child/'assembly')
        import water_review
        record = self.root/'observations'
        self.enterContext(patch.object(water_review, '_observation_dir', return_value=record))
        save(record/'record.json', dict(site='test'))
        (record/'observation.npz').touch()
        for name in ('built.npy', 'solids.npz', 'inventory.json'):
            (base/name).touch()
            (child/'assembly'/name).touch()
        save(child/'surface.json', dict(parent=self.root.name, tag='views',
                                        record=sha(record/'record.json'),
                                        inputs=water_review.parent_inputs(self.root, 'views')))
        return child

    def test_the_child_must_keep_every_original_link(self):
        from scene_pipeline.buildings.handoff import SHARED_INPUTS
        import water_review as review
        child = self.child()
        out = child/'assembly'
        before = review.artifacts(out)
        self.assertIn('survey', before)
        for name in SHARED_INPUTS:
            link = child/name
            other = child/('another_' + name)
            other.symlink_to(self.root/name)
            link.unlink()
            with self.subTest(missing=name), self.assertRaisesRegex(ValueError, 'handoff'):
                try:
                    review.artifacts(out)
                except OSError as ex:
                    self.fail(f'file access before handoff check: {ex}')
            link.symlink_to(other)
            self.assertTrue(link.samefile(self.root/name))
            with self.subTest(indirect=name), self.assertRaisesRegex(ValueError, 'handoff'):
                review.artifacts(out)
            link.unlink()
            link.symlink_to(self.root/name)
        self.assertEqual(review.artifacts(out), before)
        for name in ('..', str(self.root), 'other/batch', None):
            save(child/'surface.json', dict(parent=name))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'parent name'):
                review.artifacts(out)

    def test_unchanged_links_do_not_hide_updated_survey_files(self):
        import water_review as review
        import coarse_reader
        from coreio import X
        child = self.child()
        path = child/'surface.json'
        out = child/'assembly'
        proof = dict(load(path), code=sha(X/'water_review.py'))
        save(path, proof)
        save(out/'water.json', dict(review=proof))
        receipt = dict(site=child.parent.name, parent=self.root.name, child=child.name, sha='model',
                       source=sha(path), checker=sha(X/'check_water_review.py'), artifacts=review.artifacts(out))
        audit = child/'diagnostics/water_checked.json'
        save(audit, receipt)
        self.assertEqual(coarse_reader.water_receipts(child, 'model'), (proof, receipt))
        for key in ('site', 'parent', 'child'):
            save(audit, dict(receipt, **{key:'another'}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'handoff'):
                coarse_reader.water_receipts(child, 'model')
        save(audit, receipt)
        for name in ('depth.json', 'semantic.json', 'undistorted.json', 'dense_plan.json',
                     'source.json', 'alignment.json', 'masks/binding.json', 'mvs/sparse/images.txt',
                     'map/water.json', 'map/water.npz', 'models.json', 'matches.json', 'features.json'):
            f = self.root/name
            data = f.read_bytes()
            f.write_bytes(data+b' ')
            with self.subTest(name=name), self.assertRaises(ValueError):
                coarse_reader.water_receipts(child, 'model')
            f.write_bytes(data)
        self.assertEqual(coarse_reader.water_receipts(child, 'model'), (proof, receipt))

    def test_crop_is_a_real_partition_of_the_input_cloud(self):
        path = self.root/'geometry/extent.json'
        extent = load(path)
        self.fuse(points=38)
        save(path, dict(extent, points=38, excluded=37))
        self.grid()
        try:
            consensus.projection_binding(self.root)
        except ValueError as ex:
            self.fail(f'valid crop rejected: {ex}')
        self.fuse()
        grid = self.root/'map/grid.npz'
        domain = self.root/'map/domain.json'
        for crop in (-1, 1):
            save(path, dict(extent, excluded=crop))
            np.savez(grid, num=np.array([[0, 1-crop]], 'i'), agree=np.ones((1, 2), 'u2'))
            save(domain, dict(load(domain), grid=sha(grid)))
            with self.subTest(crop=crop), self.assertRaisesRegex(ValueError, 'point count'):
                consensus.projection_binding(self.root)

    def grid_scene(self):
        from PIL import Image
        from plyfile import PlyData, PlyElement
        work = self.root/'geometry'
        (work/'extent.json').unlink()
        image = self.root/'mvs/images'/self.name
        image.parent.mkdir()
        Image.new('RGB', (24, 16)).save(image)
        self.images = {self.name:sha(image)}
        self.register()
        semantic_job(self.root, self.images, 16, 24)
        # Four by eight cells with 36 samples each. The camera sees only a subset.
        y, x = np.indices((4, 8))
        points = np.zeros(36*x.size, dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                                            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
        for key, coords in [('x', x), ('y', y)]:
            points[key] = np.repeat((coords + .5) * .5, 36)
        PlyData([PlyElement.describe(points, 'vertex')]).write(self.root/'mvs/fused.ply')
        self.fuse(len(points))
        return Scene(self.root), x

    def test_real_grid_producer_and_vote_consumer(self):
        from observation import survey
        from votes import fuse
        scene, x = self.grid_scene()
        work = scene.work
        survey(scene, [0, 4, 0, 2])
        self.assertEqual(load(work/'survey.json')['points'], x.size)
        path = work/'cloud.npz'
        raw = path.read_bytes()
        path.write_bytes(raw + b' ')
        with self.assertRaisesRegex(ValueError, 'measured grid'):
            fuse(scene)
        path.write_bytes(raw)
        grid, plane = fuse(scene)
        np.testing.assert_array_equal(grid['num'], np.full(x.shape, 36))
        np.testing.assert_array_equal(plane['z'], np.zeros(x.shape))
        self.assertTrue(plane['good'].all())
        water_survey.check_map(scene)
        consensus.projection_binding(self.root)

    def dry_map(self):
        # Use a valid empty partition. A downstream decoder error on
        # placeholder bytes would mask a missing provenance check.
        from observation import persist
        from test_water_regions import plane, initial
        folder = self.root/'map'
        p = plane(np.zeros((1, 2)), np.zeros((1, 2), bool))
        water, evidence = initial(p)
        self.assertEqual(evidence['cells'], 0)
        persist(folder/'plane.npz', **p)
        persist(folder/'water.npz', **water)
        save(folder/'water.json', evidence)
        domain = folder/'domain.json'
        save(domain, dict(load(domain), plane=sha(folder/'plane.npz')))

    @patch('builders._assembly.assemble', side_effect=AssertionError('unverified map'))
    def test_measured_grid_and_vote_sources_cannot_be_exchanged(self, assemble):
        self.dry_map()
        import builders
        scene = Scene(self.root, check=False)
        work = scene.work
        data, digest = water_survey.read_grid(scene)
        receipt = load(work/'survey.json')
        self.assertEqual(digest, fingerprint(receipt))
        np.testing.assert_array_equal(data['num'], [[0, 1]])
        self.assertEqual(receipt['inputs'].keys(),
                         {'fusion.json', 'depth.json', 'undistorted.json', 'geometry/extent.json',
                          'source.json', 'dense_plan.json', 'alignment.json'})
        for name in [*receipt['inputs'], 'geometry/cloud.npz', 'map/semantic_votes.npz',
                     'map/evidence.json', 'map/grid.npz', 'map/plane.npz', 'semantic.json']:
            path = self.root/name
            before = path.read_bytes()
            path.write_bytes(before + b' ')
            for step in (lambda:builders.build(scene), lambda:consensus.projection_binding(self.root)):
                with self.subTest(name=name, step=step), self.assertRaises(ValueError):
                    step()
            if name in receipt['inputs'] or name == 'geometry/cloud.npz':
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'measured grid'):
                    water_survey.read_grid(scene)
            path.write_bytes(before)
            self.assertFalse((self.root/'base').exists())
        assemble.assert_not_called()
        water_survey.check_map(scene)

    def test_missing_grid_or_changed_census_expires_the_votes(self):
        scene = Scene(self.root, check=False)
        path = self.root/'geometry/survey.json'
        data = load(path)
        path.unlink()
        for step in (lambda:water_survey.read_grid(scene), lambda:consensus.projection_binding(self.root)):
            with self.assertRaisesRegex(ValueError, 'missing measured grid'):
                step()
        for key in ('cells', 'observed', 'views', 'points', 'valid', 'D2'):
            for value in (data[key] + 1, float(data[key])):
                save(path, dict(data, **{key:value}))
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, 'summary'):
                    water_survey.read_grid(scene)
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, 'binding'):
                    consensus.projection_binding(self.root)
        save(path, data)
        scene.set_box([0, .5, 0, 1])
        with self.assertRaisesRegex(ValueError, 'summary'):
            water_survey.read_grid(scene)
        scene.set_box([.5, 1.5, 0, .5])
        with self.assertRaisesRegex(ValueError, 'summary'):
            water_survey.read_grid(scene)

    @patch('builders._assembly.assemble', side_effect=AssertionError('unverified map'))
    def test_assembly_requires_the_original_vote_domain(self, assemble):
        self.dry_map()
        from builders import build
        scene = Scene(self.root, check=False)
        path = scene.out/'domain.json'
        domain = load(path)
        for change in (dict(views=[]), dict(total=1), dict(extent=[1, 2, 0, .5]),
                       dict(survey={}), dict(survey=dict(domain['survey'], version=True))):
            save(path, dict(domain, **change))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'water'):
                build(scene)
            self.assertFalse((self.root/'base').exists())
        assemble.assert_not_called()

    def test_equal_count_shifted_pool_never_enters_assembly(self):
        import builders
        import water_guard
        from observation import persist
        from test_water_regions import plane, initial
        xx = np.indices((18, 36))[1]
        p = plane(np.zeros(xx.shape), (xx >= 4) & (xx < 14))
        other = plane(np.zeros(xx.shape), (xx >= 5) & (xx < 15))
        raw, ledger = initial(p)
        wrong, other_ledger = initial(other)
        self.assertEqual(ledger, other_ledger)
        self.assertEqual(ledger['cells'], 180)
        self.assertEqual(np.count_nonzero(raw['w'] != wrong['w']), 36)
        path = self.root/'geometry/extent.json'
        bounds = [0, 18, 0, 9]
        save(path, dict(load(path), shape=list(xx.shape), bounds=bounds))
        folder = self.root/'map'
        persist(folder/'plane.npz', **p)
        domain = folder/'domain.json'
        num = np.zeros(xx.shape, 'i')
        num[0, 1] = 1
        persist(folder/'grid.npz', num=num, agree=np.ones(xx.shape, 'u2'))
        save(domain, dict(load(domain), plane=sha(folder/'plane.npz'), grid=sha(folder/'grid.npz'),
                          extent=bounds, total=xx.size))
        self.grid(xx.shape)
        scene = Scene(self.root, check=False)
        full = self.enterContext(patch.object(builders._assembly, 'assemble', return_value=folder))
        for guarded in (False, True):
            if guarded:
                save(self.root/'variant.json', dict(guard=sha(water_guard.__file__)))
                expected, proof = water_guard.screen(raw, ledger, p)
                shifted, _ = water_guard.screen(wrong, other_ledger, other)
            else:
                expected, proof, shifted = raw, ledger, wrong
            save(folder/'water.json', proof)
            persist(folder/'water.npz', **expected)
            self.assertEqual(builders.build(scene), folder)
            full.reset_mock()
            persist(folder/'water.npz', **shifted)
            with self.subTest(guarded=guarded), self.assertRaisesRegex(ValueError, 'W1'):
                builders.build(scene)
            persist(folder/'water.npz', **expected)
            for change in ('level', 'origin', 'version', 'support', 'banks', 'unversioned'):
                from copy import deepcopy
                data, info = deepcopy((expected, proof))
                if change == 'level':
                    data['level'][data['w'] > 0] = .125
                    info['bodies'][0]['level'] = .125
                if change == 'origin':
                    data['initial_body'][data['w'] > 0] = 2
                if change == 'version':
                    info['partition']['version'] = float(info['partition']['version'])
                if change == 'support':
                    info['bodies'][0]['inside_support'] += 1
                if change == 'banks':
                    info['bodies'][0]['sectors'] = [99]
                if change == 'unversioned':
                    del data['initial_body'], data['rejection'], info['partition']
                persist(folder/'water.npz', **data)
                save(folder/'water.json', info)
                message = 'unversioned water map' if change == 'unversioned' else 'W1'
                with self.subTest(guarded=guarded, change=change), self.assertRaisesRegex(ValueError, message):
                    builders.build(scene)
            full.assert_not_called()
        save(self.root/'variant.json', dict(guard='expired'))
        persist(folder/'water.npz', **expected)
        save(folder/'water.json', proof)
        with self.assertRaisesRegex(ValueError, 'changed water guard'):
            builders.build(scene)
        (self.root/'variant.json').unlink()
        with self.assertRaisesRegex(ValueError, 'W1 partition fields'):
            builders.build(scene)
        full.assert_not_called()

    def test_actual_points_match_the_verified_fusion_during_decode(self):
        import observation
        from plyfile import PlyData
        scene, _ = self.grid_scene()
        old = scene.cloud.read_bytes()
        read = PlyData.read
        replacement = read(scene.cloud, mmap=False)
        replacement['vertex']['z'][:] = 1.5
        replacement.write(scene.cloud)
        with self.assertRaisesRegex(ValueError, 'point cloud changed'):
            scene.points()
        scene.cloud.write_bytes(old)

        def reopen(file, **kwargs):
            # Swap only the path. A decoder reading the verified snapshot
            # must still read the flat original.
            replacement.write(scene.cloud)
            return read(file, **kwargs)

        with patch.object(PlyData, 'read', side_effect=reopen):
            xyz, rgb = scene.points()
        self.assertEqual(len(xyz), 1152)
        self.assertEqual(xyz.shape, rgb.shape)
        np.testing.assert_array_equal(xyz[:, 2], np.zeros(len(xyz)))
        self.assertNotEqual(old, scene.cloud.read_bytes())
        scene.cloud.write_bytes(old)
        with self.assertRaisesRegex(ValueError, 'unverified point cloud'):
            Scene(self.root, check=False).points()
        save(self.root/'fusion.json', dict(load(self.root/'fusion.json'), tag='replaced'))
        with self.assertRaisesRegex(ValueError, 'after verification'):
            observation.survey(scene, [0, 4, 0, 2])

    def test_changed_depth_after_camera_load_and_malformed_samples(self):
        scene, _ = self.grid_scene()
        initial = self.depth.read_bytes()
        verified = scene.read_depth(self.name)
        self.assertEqual(verified[6, 11], 7.)
        self.depth.write_bytes(initial[:-4] + np.array([15], '<f4').tobytes())
        with self.assertRaisesRegex(ValueError, 'depth changed'):
            scene.read_depth(self.name)
        for data in (initial[:-4], initial + b' ', initial[:-4] + np.array([np.nan], '<f4').tobytes()):
            self.depth.write_bytes(data)
            scene.depths[self.name]['z_sha'] = sha(self.depth)
            with self.subTest(length=len(data)), self.assertRaisesRegex(ValueError, 'depth'):
                scene.read_depth(self.name)

    def test_sources_expiring_during_a_pass_cannot_publish_a_receipt(self):
        import observation
        import votes
        scene, _ = self.grid_scene()
        survey = scene.work/'survey.json'
        domain = scene.out/'domain.json'
        survey.unlink()
        domain.unlink()
        fusion = scene.root/'fusion.json'
        verified = fusion.read_bytes()
        grab = observation.grids_from_depth

        def changed(*args):
            fusion.write_bytes(verified + b' ')
            return grab(*args)

        with patch.object(observation, 'grids_from_depth', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'during gridding'):
                observation.survey(scene, [0, 4, 0, 2])
        self.assertFalse(survey.exists())
        fusion.write_bytes(verified)
        observation.survey(scene, [0, 4, 0, 2])
        video = scene.video
        cloud = scene.work/'cloud.npz'

        def switched(name):
            cloud.write_bytes(cloud.read_bytes() + b' ')
            return video(name)

        with patch.object(scene, 'video', side_effect=switched):
            with self.assertRaisesRegex(ValueError, 'measured grid'):
                votes.fuse(scene)
        self.assertFalse(domain.exists())

    def test_grid_shape_and_single_open_are_independent(self):
        scene = Scene(self.root, check=False)
        scene.shape = (2, 1)
        with self.assertRaisesRegex(ValueError, 'summary'):
            water_survey.read_grid(scene)
        scene.shape = (1, 2)
        path = scene.work/'cloud.npz'
        actual, digest = water_survey.read_grid(scene)
        check = water_survey._checked

        def replace(root, verified):
            record = check(root, verified)
            other = dict(actual, z=actual['z'] + 1.5)
            np.savez(path, **other)
            return record

        with patch.object(water_survey, '_checked', side_effect=replace):
            grid, current = water_survey.read_grid(scene)
        self.assertEqual(current, digest)
        np.testing.assert_array_equal(grid['z'], [[0., 0.]])
        with self.assertRaisesRegex(ValueError, 'measured grid'):
            water_survey.read_grid(scene)

    def test_projection_checks_an_independent_decoders_output_shape(self):
        scene = Scene(self.root, check=False)
        with patch.object(scene, 'read_depth', return_value=np.zeros((24, 16), '<f4')):
            with self.assertRaisesRegex(ValueError, 'depth map differs from camera'):
                consensus.projected(scene, np.ones((1, 2), int), np.zeros((1, 2)))

    def test_w1_uses_the_registered_camera_for_gridding_and_votes(self):
        import observation
        scene, _ = self.grid_scene()
        decode = observation.pc.Reconstruction
        camera = self.sparse/'cameras.txt'
        data = camera.read_bytes()
        for name, old, new in [('cameras.txt', b'12 8', b'11 8'),
                               ('images.txt', b'-0.5 ', b'-1.0 ')]:
            src = self.sparse/name
            primary = src.read_bytes()
            other = primary.replace(old, new)
            self.assertNotEqual(primary, other)
            src.write_bytes(other)
            for check, semantic in [(True, True), (True, False), (False, True)]:
                with self.subTest(file=name, full=check, masks=semantic):
                    with self.assertRaisesRegex(ValueError, 'calibration'):
                        Scene(self.root, check=check, semantic=semantic)
            src.write_bytes(primary)

        def replacing(folder):
            camera.write_bytes(data.replace(b'12 8', b'11 8'))
            try:
                return decode(folder)
            finally:
                camera.write_bytes(data)

        with patch.object(observation.pc, 'Reconstruction', side_effect=replacing) as read:
            same = Scene(self.root)
        read.assert_called_once()
        self.assertFalse(Path(read.call_args.args[0]).exists())
        np.testing.assert_array_equal(same.fs[self.name][3], scene.fs[self.name][3])
        camera.write_bytes(data.replace(b'12 8', b'11 8'))
        self.register()
        self.fuse(1152)
        self.assertEqual(Scene(self.root).fs[self.name][3][0, 2], 11.)

    def test_recalibration_never_updates_an_open_projection(self):
        before = Scene(self.root, check=False)
        self.pose(0.)
        self.register()
        self.fuse()
        self.grid()
        with self.assertRaisesRegex(ValueError, 'stale camera inputs'):
            consensus.projected(before, np.ones((1, 2), int), np.zeros((1, 2)))
        np.testing.assert_array_equal(self.read()['count'][:, 8], [0, 0])

    def test_voting_cannot_mix_loaded_views_with_new_receipts(self):
        from observation import survey
        from votes import fuse
        scene, _ = self.grid_scene()
        survey(scene, [0, 4, 0, 2])
        domain = scene.out/'domain.json'
        domain.unlink()
        for key in ('undistorted.json', 'depth.json', 'semantic.json'):
            receipt = self.root/key
            saved = receipt.read_bytes()
            save(receipt, dict(load(receipt), generation=2))
            if key != 'semantic.json':
                self.fuse(1152)
                survey(Scene(self.root), [0, 4, 0, 2])
            with self.subTest(ledger=key), self.assertRaisesRegex(ValueError, 'stale camera inputs'):
                fuse(scene)
            self.assertFalse(domain.exists())
            receipt.write_bytes(saved)
            self.fuse(1152)
            survey(Scene(self.root), [0, 4, 0, 2])
        fuse(scene)
        self.assertTrue(domain.is_file())

    def test_undistorted_calibration_must_exist_before_decode(self):
        import observation
        moved = self.sparse.with_name('held')
        self.sparse.rename(moved)
        with patch.object(observation.pc, 'Reconstruction') as read:
            with self.assertRaisesRegex(ValueError, 'missing undistorted calibration'):
                Scene(self.root, check=False)
            read.assert_not_called()
        moved.rename(self.sparse)
        # A camera receipt that expires during loading must not be
        # captured as the input for a different, fresh survey.
        self.grid_scene()
        original = observation.pc.Reconstruction

        def expired(folder):
            model = original(folder)
            self.pose(0.)
            self.register()
            self.fuse(1152)
            return model

        with patch.object(observation.pc, 'Reconstruction', side_effect=expired):
            with self.assertRaisesRegex(ValueError, 'stale camera inputs'):
                Scene(self.root)

    def test_signed_frames_must_still_belong_to_the_measurement(self):
        root = self.root
        binding = root/'masks/binding.json'
        valid = load(binding)
        for wrong in (dict(names={'other.jpg':'other'}), dict(valid, method='unrelated')):
            save(binding, wrong)
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, 'semantic cache'):
                consensus.projection_binding(root)
        save(binding, valid)
        mask = root/'masks/view.npz'
        note = mask.with_suffix('.npz.receipt.json')
        record = load(note)
        save(note, dict(record, sha256='other'))
        with self.assertRaisesRegex(ValueError, 'mask receipt'):
            consensus.projection_binding(root)
        save(note, record)
        initial = consensus.projection_binding(root)
        for file in (mask, self.depth):
            before = file.read_bytes()
            file.unlink()
            with self.subTest(file=file), self.assertRaisesRegex(ValueError, 'water (mask|depth)'):
                consensus.projection_binding(root)
            file.write_bytes(before[:-1] + bytes([before[-1] ^ 1]))
            with self.subTest(file=file), self.assertRaisesRegex(ValueError, 'water (mask|depth)'):
                consensus.projection_binding(root)
            copy = self.root/'copy'
            copy.write_bytes(before)
            file.unlink()
            file.symlink_to(copy)
            with self.subTest(file=file), self.assertRaisesRegex(ValueError, 'water (mask|depth)'):
                consensus.projection_binding(root)
            file.unlink()
            copy.replace(file)
            self.assertEqual(consensus.projection_binding(root), initial)

    def test_local_receipt_cannot_enter_the_scene_index_without_its_survey(self):
        import coarse_reader as reader
        import shutil
        import water_review
        from coreio import X
        key = self.root.parent.name
        source = load(self.root/'source.json')
        save(self.root/'source.json', dict(source, resolutions=['24x16']))
        save(self.root/'models.json', dict(source=source['digest'], total=1, registered=1))
        self.grid()
        child = self.child()
        base = child/'assembly'
        work = self.root/'test_index'
        for script in ('water_review.py', 'check_water_review.py'):
            work.mkdir(exist_ok=True)
            shutil.copyfile(X/script, work/script)
        save(work/key/'SOURCE.json', dict(sha256='archive', count=1, license='CC BY 4.0'))
        save(work/'sources.json', {key:['synthetic', '', '', '', 'archive', '', 'synthetic']})
        cloud = load(child/'fusion.json')
        proof = work/'checks'/key/'point01'
        save(proof/'quality.json', dict(cloud=cloud['cloud'], points=1,
                                        summary=dict(registered=1), view=dict(points=1, excluded=0)))
        for path in (proof/'support.png', base/'scene.png', base/'overhead.png',
                     base/'Scene0.png', child/'diagnostics/source.png'):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        model = sha(base/'Scene.blend')
        save(base/'qa.json', dict(sha=model, errors=[], size=0))
        health = dict(sha=model, registered=1, unused=0, layers={'0':1, '1':2}, visible=0,
                      ref=0, camera_fit=dict(xyz=0), area_m2=1, fill_share=0, source=0,
                      candidates=[], step_gt1=0, no_nearby_anchor=0, wheel_gt20cm=0,
                      missing_contacts=0, unclassified_active=0, water=1, water_provisional=1)
        save(child/'diagnostics/health.json', health)
        page = work/'reading/view/场景检查.html'
        page.parent.mkdir(parents=True)
        page.write_text('const SC={"scene":"' + model + '","full":1,"engineer":2,"faces":4}')
        surface = child/'surface.json'
        survey = dict(load(surface), code=sha(X/'water_review.py'), new_water=1,
                      added=1, returned_bed=0, former_ground=0, shifted=0, direct_preserved=0,
                      old_disputed=0, new_disputed=0, old_ambiguous=1, new_ambiguous=0,
                      detail=[dict(add=1, minimum_directions=3)])
        save(surface, survey)
        save(base/'water.json', dict(review=survey))
        record = dict(batch=child.name, folder='view', existing=True, caption='test')

        def sign():
            audit = dict(site=key, parent=self.root.name, child=child.name, sha=model,
                         provisional=1, checker=sha(X/'check_water_review.py'),
                         source=sha(surface), artifacts=water_review.artifacts(base))
            save(child/'diagnostics/water_checked.json', audit)
            self.assertEqual(reader.water_receipts(child, model), (survey, audit))
            return audit

        with patch.multiple(reader, X=work, U=work, path_for=lambda *_:child):
            self.assertIn('survey', sign()['artifacts'])
            scene = reader.prepare(key, record, work/'valid')
            self.assertEqual(scene['review']['added'], 1)
            (self.root/'map/domain.json').unlink()
            self.assertNotIn('survey', sign()['artifacts'])
            with self.assertRaisesRegex(ValueError, 'mapped survey'):
                reader.prepare(key, record, work/'invalid')
            self.assertFalse((work/'invalid').exists())

    def test_evidence_and_protection_layers_expire_independently(self):
        import water_review
        child = self.child()
        proof = load(child/'surface.json')
        expected = {'built.npy', 'inventory.json', 'solids.npz', 'grid.npz', 'plane.npz',
                    'evidence.json', 'domain.json', 'semantic_votes.npz'}
        primary = {'land.npz', 'materials.npz', 'water.npz', 'water.json', 'Scene.blend'}
        self.assertEqual(set(proof['inputs']['parent']), expected | primary)
        self.assertEqual(set(proof['inputs']), {'version', 'parent', 'record', 'rays'})
        out = child/'assembly'
        verified = water_review.artifacts(out)
        for root, names, reason in [(self.root/'assembly', expected | primary, 'parent assembly'),
                                    (out, expected, 'changed water input'),
                                    (self.root/'observations', ['record.json', 'observation.npz'], 'evidence')]:
            for name in sorted(names):
                path = root/name
                obj = path.read_bytes()
                path.write_bytes(obj+b' ')
                with self.subTest(batch=root, layer=name), self.assertRaisesRegex(ValueError, reason):
                    water_review.artifacts(out)
                path.write_bytes(obj)
        for wrong in (dict(parent=self.root.name), dict(proof, tag=False),
                      dict(proof, record='stale'), dict(proof, inputs=None),
                      dict(proof, inputs=dict(proof['inputs'], version=True))):
            save(child/'surface.json', wrong)
            with self.assertRaisesRegex(ValueError, 'evidence'):
                water_review.artifacts(out)
        save(child/'surface.json', proof)
        self.assertEqual(water_review.artifacts(out), verified)

    def test_loaded_origin_and_both_components_must_match_the_domain(self):
        import observation
        path = self.root/'geometry/extent.json'
        original = load(path)

        def moved(src):
            if src == path:
                return dict(original, bounds=[1, 2, 0, .5])
            return load(src)

        with patch.object(observation, 'load', side_effect=moved):
            cached = Scene(self.root, check=False)
        same = Scene(self.root, check=False)
        self.assertEqual(same.shape, cached.shape)
        np.testing.assert_array_equal(cached.o, [1., 0.])
        np.testing.assert_array_equal(same.o, [0., 0.])

        def project(scene):
            return consensus.projected(scene, np.ones((1, 2), int), np.zeros((1, 2)))[0]

        for step in (water_survey.read_grid, project):
            with self.assertRaisesRegex(ValueError, 'extent|summary'):
                step(cached)
            for delta in ((0., .5), (-.5, 0.), (1.e-10, -1.e-10)):
                same.o = np.asarray(delta)
                with self.subTest(step=step, delta=delta), self.assertRaisesRegex(ValueError, 'extent|summary'):
                    step(same)
        same.o = np.zeros(2)
        np.testing.assert_array_equal(project(same)['count'][:, 8], [1, 0])
        original_check = consensus.checked_depth

        def change_after_check(*args, **kwargs):
            verified = original_check(*args, **kwargs)
            same.o[:] = 100.
            return verified

        with patch.object(consensus, 'checked_depth', side_effect=change_after_check):
            np.testing.assert_array_equal(project(same)['count'][:, 8], [1, 0])

    def test_open_projection_cannot_fall_back_to_a_depth_preflight(self):
        scene = Scene(self.root, check=False)
        self.sparse.rename(self.sparse.with_name('held'))
        receipt = self.root/'undistorted.json'
        for data in (load(receipt), dict(images=self.images)):
            save(receipt, data)
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, 'missing projection calibration'):
                consensus.projected(scene, np.ones((1, 2), int), np.zeros((1, 2)))

    def test_binary_camera_model_and_shadow_text_must_match_production(self):
        import pycolmap
        reader = pycolmap.Reconstruction(self.sparse)
        reader.write_binary(self.sparse)
        texts = {p:p.read_bytes() for p in self.sparse.glob('*.txt')}
        only = self.sparse/'cameras.bin'
        model = only.read_bytes()
        for f in texts:
            f.unlink()
        for mixed in (False, True):
            if mixed:
                for f, data in texts.items():
                    f.write_bytes(data.replace(b'12 8', b'11 8'))
            self.register()
            self.fuse()
            self.grid()
            with self.subTest(shadow=mixed):
                try:
                    scene = Scene(self.root, check=False)
                except ValueError as exc:
                    self.fail(f'valid binary calibration rejected: {exc}')
                self.assertEqual(scene.fs[self.name][3][0, 2], 12.)
                np.testing.assert_array_equal(self.read()['count'][:, 8], [1, 0])
                only.write_bytes(model + b' ')
                with self.assertRaisesRegex(ValueError, 'calibration'):
                    Scene(self.root, check=False)
                only.write_bytes(model)
        (self.sparse/'cameras.txt').write_bytes(texts[self.sparse/'cameras.txt'])
        with self.assertRaisesRegex(ValueError, 'calibration'):
            Scene(self.root, check=False)
