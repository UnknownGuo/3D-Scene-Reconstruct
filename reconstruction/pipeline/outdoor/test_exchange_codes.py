"""Face codes must round-trip without allocating a string for every terrain triangle."""

import tempfile
import unittest

import numpy as np
from scene_pipeline.welded.exchange import EV, MAT, normalize, put, read


class ExchangeCodes(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = put(
                folder,
                "sample",
                "Terrain",
                "terrain",
                np.eye(3),
                [[0, 1, 2]],
                np.array([MAT.index("water")], "u1"),
                np.array([0], "i4"),
            )
            obj = read(path)
            self.assertEqual(obj["mat"].tolist(), ["water"])
            self.assertEqual(obj["evidence"].tolist(), ["observed"])

    def test_no_wrap_or_shape_coercion(self):
        for values in [[-1], [256], [len(EV)], [[0]], [True], [0.0]]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                normalize(values, EV, 1)
