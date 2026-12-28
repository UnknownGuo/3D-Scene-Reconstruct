"""Exercise the same block traversal as Blender, including a short final block."""
from types import SimpleNamespace
import unittest

import numpy as np

from scene_pipeline.welded.reopen import geo
from scene_pipeline.welded.rtmodel import FACETS


class Buffer:
    def __init__(self, **fields):
        self.fields = fields

    def __len__(self):
        return len(next(iter(self.fields.values())))

    def foreach_get(self, key, out):
        out[:] = self.fields[key].ravel()


class FiniteGeometry(unittest.TestCase):
    def setUp(self):
        self.vertices = np.zeros((80004, 3), np.float32)
        self.reference = self.vertices.copy()
        self.triangles = np.arange(len(self.vertices), dtype=np.int32).reshape(-1, 3)
        self.attr = np.zeros(len(self.triangles), FACETS)
        fields = ("source_code", "region_id", "radio_class", "surface_role")
        mesh = SimpleNamespace(
            vertices=Buffer(co=self.vertices),
            loops=Buffer(vertex_index=self.triangles.ravel()),
            polygons=Buffer(loop_start=self.triangles[:, 0], use_smooth=np.zeros(len(self.attr))),
            attributes={
                key: SimpleNamespace(domain="FACE", data_type="INT",
                                     data=Buffer(value=np.zeros(len(self.attr))))
                for key in fields
            },
        )
        self.ob = SimpleNamespace(name="mesh", matrix_world=np.eye(4), data=mesh)

    def check(self):
        return geo(self.ob, self.reference, self.triangles, self.attr)

    def test_drift_and_nonfinite_in_both_blocks(self):
        self.assertEqual(self.check(), 0)
        for index in (0, 40000, 79999, 80000, 80002, 80003):
            for invalid in (np.nan, np.inf, -np.inf, 3.0):
                for drift in (0., 3.):
                    with self.subTest(index=index, invalid=invalid, drift=drift):
                        self.vertices.fill(0)
                        self.vertices[index, 0] = invalid
                        self.vertices[index ^ 1, 2] = drift
                        with self.assertRaises(ValueError):
                            self.check()

    def test_reference_and_world_are_finite(self):
        for source in (self.reference, self.ob.matrix_world):
            with self.subTest(shape=source.shape):
                source[0, 2] = np.nan
                with self.assertRaises(ValueError):
                    self.check()
                source[0, 2] = 0
