"""Synthetic checks for projection counters, empty ground support and water accounting."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy import ndimage as nd

from coreio import load, save


def isolated_votes():
    def module(name):
        spec = importlib.util.spec_from_file_location(
            "_test_" + name, Path(__file__).with_name(name + ".py"))
        obj = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(obj)
        return obj

    def keep(mask, minimum):
        labels, _ = nd.label(mask)
        return mask & (np.bincount(labels.ravel())[labels] >= minimum)

    def compact(mask, connectivity):
        labels, count = nd.label(mask, np.ones((3, 3)))
        return count + 1, labels

    deps = {name: Mock() for name in (
        'pycolmap', 'plyfile', 'geometry', 'vote3d', 'skimage.morphology',
        'domain', 'surface_classes')}
    deps.update(cv2=SimpleNamespace(connectedComponents=compact),
                core=Mock(keep=keep, clip8=lambda a: a.clip(0, 255).astype('u1')))
    with patch.dict(sys.modules, deps):
        sys.modules['observation'] = module('observation')
        return module('votes')


class VoteBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.votes = isolated_votes()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.q = SimpleNamespace(root=root, out=root, work=root, shape=(40, 15),
                                 size=600, bounds=[0, 7.5, 0, 20])
        save(root / 'semantic.json', {})

    def fuse(self, views, positive, *, depth=True):
        q = self.q
        good = np.zeros(q.shape, bool)
        good[:, 0] = True
        np.savez(q.work / 'cloud.npz', z=good.astype(float), good=good,
                 grade=np.zeros(q.shape), e=np.zeros_like(good),
                 num=good.astype(int), rgb=np.zeros((*q.shape, 3), 'u1'))
        # A 40-cell strip seven metres from support. Only the water vote can cover it.
        ii = np.flatnonzero(np.indices(q.shape)[1] == 14)
        hits = ii, np.zeros(40, int), np.arange(40), np.full(40, 10.), np.ones(40)
        q.fs = dict.fromkeys(range(views), (None, None, [0., 0., 10.]))
        q.names = list(q.fs)
        image = np.zeros((40, 1, 3), 'u1')
        aux = np.zeros((7, 40, 1), 'u1')
        z = np.full((40, 1), 10.)
        mask = np.full((40, 1), 32, 'u1')
        dry = np.zeros_like(mask)
        unknown = np.zeros_like(z)
        q.video = lambda i: (z if depth and i == 0 else unknown, image,
                             mask if i < positive else dry, aux)
        rays = SimpleNamespace(test=lambda frame, cos=None: hits if cos else None)
        with patch.object(self.votes, 'Rays', lambda *args: rays), \
                patch.object(self.votes, 'log', lambda *args: None):
            return self.votes.fuse(q)[1]

    def test_more_views_than_the_counter_can_store(self):
        self.q.fs = range(65536)
        for fn, args in ((self.votes.fuse, ()), (self.votes.materials, ({}, {}))):
            with self.subTest(fn=fn.__name__), self.assertRaisesRegex(ValueError, 'vote capacity'):
                fn(self.q, *args)

    def test_large_water_majority(self):
        p = self.fuse(32768, 32768)
        self.assertEqual(p['v'].dtype, np.uint16)
        self.assertTrue((p['v'][:, 14, 4] == 32768).all())
        self.assertEqual(p['e'].sum(), 40)

    def test_exact_half_and_below_half(self):
        for n, expected in [(2, 0), (3, 40)]:
            with self.subTest(n=n):
                p = self.fuse(6, n)
                self.assertEqual(p['e'].sum(), expected)
                self.assertTrue((p['v'][:, 14, 2] == 6).all())
                self.assertTrue((p['v'][:, 14, 3] == 1).all())
                self.assertTrue((p['zl'][:, 14] == 0.).all())

    def test_no_ground_samples(self):
        with self.assertRaisesRegex(ValueError, 'no near-ground rays'):
            self.fuse(2, 2, depth=False)
        self.assertFalse((self.q.out / 'plane.npz').exists())

    def water(self, height):
        q = self.q
        p = dict(good=np.ones(q.shape, bool), z=np.full(q.shape, height),
                 grade=np.zeros(q.shape),
                 v=np.tile(np.array([2, 0, 2, 2, 2, 0, 2, 2], 'u2'), (*q.shape, 1)))
        self.votes.water(q, p)
        return load(q.out / 'water.json')

    def test_nonfinite_height_rejected(self):
        report = self.water(np.nan)
        self.assertEqual(report['bodies'], [])
        self.assertEqual(report['cells'], 0)
        self.assertEqual(report['rejected'], [dict(cells=self.q.size, reason='non-finite level')])

    def test_valid_water_unchanged(self):
        report = self.water(4.)
        self.assertEqual(report['cells'], self.q.size)
        self.assertEqual(report['bodies'][0]['level'], 4.)
        self.assertEqual(report['rejected'], [])


if __name__ == '__main__':
    unittest.main()
