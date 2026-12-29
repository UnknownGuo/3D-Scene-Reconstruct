"""Project a registered camera, a foreground pixel and a clear pixel on disk."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from coreio import fingerprint, load, save, sha
from observation import Scene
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
        self.assertNotEqual(consensus.projection_binding(self.root), before)
        np.testing.assert_array_equal(self.read()['count'][:, 8], [0, 0])
        save(self.root/'undistorted.json', dict(images=self.images))
        with self.assertRaisesRegex(ValueError, 'calibration'):
            consensus.projection_binding(self.root)

    def test_same_pixel_count_cannot_change_depth_stride(self):
        self.write_depth(header=b'48&8&1&')
        self.fuse()
        with self.assertRaisesRegex(ValueError, 'depth map'):
            self.read()
        for size in [None, (48, 8), (24., 16)]:
            self.write_depth(size=size)
            self.fuse()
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
        after = consensus.projection_binding(self.root)
        self.assertNotEqual(before['fusion.json'], after['fusion.json'])
        self.pose(0.)
        self.register()
        with self.assertRaisesRegex(ValueError, 'dense sources'):
            self.read()
        self.fuse()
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
        save(child/'surface.json', dict(parent=self.root.name))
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
