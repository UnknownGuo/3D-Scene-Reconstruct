"""Project a registered camera, a foreground pixel and a clear pixel on disk."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from coreio import fingerprint, load, save, sha
from observation import Scene
from scene_pipeline.calibration import calibration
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
        save(root/'source.json', dict(files=files, digest=fingerprint(files)))
        save(root/'alignment.json', dict(projection='metre'))
        save(root/'geometry/extent.json', dict(bounds=[0, 1, 0, .5]))
        save(root/'dense_plan.json', dict(images=[self.name], source=fingerprint(files),
                                           alignment=sha(root/'alignment.json')))
        semantic_job(root, self.images, 16, 24)
        self.depth = mvs/'stereo/depth_maps'/(self.name+'.geometric.bin')
        self.depth.parent.mkdir(parents=True)
        self.write_depth()
        # Only the input binding reads these bytes, no map is being signed.
        (root/'map').mkdir()
        for key in ('plane.npz', 'water.npz', 'water.json', 'grid.npz'):
            (root/'map'/key).touch()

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
        self.assertNotEqual(consensus.projection_binding(self.root), before)
        np.testing.assert_array_equal(self.read()['count'][:, 8], [0, 0])
        save(self.root/'undistorted.json', dict(images=self.images))
        with self.assertRaisesRegex(ValueError, 'calibration'):
            consensus.projection_binding(self.root)

    def test_same_pixel_count_cannot_change_depth_stride(self):
        self.write_depth(header=b'48&8&1&')
        with self.assertRaisesRegex(ValueError, 'depth map'):
            self.read()
        for size in [None, (48, 8), (24., 16)]:
            self.write_depth(size=size)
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
        with self.assertRaisesRegex(ValueError, 'survey plan'):
            consensus.projection_binding(self.root)
