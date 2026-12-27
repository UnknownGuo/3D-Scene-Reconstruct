"""The dense and interrupted-run readers must agree for small binary maps."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dense import checkmap
from recover_mvs import one, pair


class DepthMaps(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.depth = Path(tmp.name) / 'depth'
        self.normal = Path(tmp.name) / 'normal'
        self.depth.write_bytes(b'2&2&1&' + np.array([1, 0, 1, 1], '<f4').tobytes())
        normals = np.zeros((3, 4), dtype='<f4')
        normals[2] = 1
        self.normal.write_bytes(b'2&2&3&' + normals.tobytes())

    def test_small_depth_and_normals(self):
        self.assertEqual(checkmap(self.depth, 2, 2, 1), 3)
        self.assertIsNone(checkmap(self.normal, 2, 2, 3))

    def test_recovery_matches_small_pair(self):
        counts = pair(self.depth, self.normal, (2, 2))
        self.assertEqual((counts['positive'], counts['total']), (3, 4))

    def test_full_read_buffer(self):
        self.depth.write_bytes(b'5&5&1&' + np.ones(25, dtype='<f4').tobytes())
        self.assertEqual(checkmap(self.depth, 5, 5, 1), 25)
        self.assertEqual(one(self.depth, (5, 5), 1).shape, (1, 25))

    def test_malformed_maps_are_rejected(self):
        raw = self.depth.read_bytes()
        for label, payload in [
                ('truncated', raw[:-1]), ('extra', raw + b'x'), ('empty', b''),
                ('wrong size', b'1&4&1&' + raw[6:]), ('invalid header', b'2&2&1'),
                ('not finite', raw[:-4] + np.array([np.nan], '<f4').tobytes())]:
            with self.subTest(case=label):
                self.depth.write_bytes(payload)
                with self.assertRaises(ValueError):
                    checkmap(self.depth, 2, 2, 1)
                with self.assertRaises(ValueError):
                    one(self.depth, (2, 2), 1)
