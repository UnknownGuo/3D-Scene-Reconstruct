"""Native export and readback contracts on generated grids, without Blender."""

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from scene_pipeline.delivery.checks import SurfaceChecks, ground_sampler
from scene_pipeline.delivery.surface import shared_heights, surface_tiles


class DeliveryModules(unittest.TestCase):
    def test_compatibility_entries_import_without_blender(self):
        script = """
import sys
for name in ('bpy', 'mathutils', 'style', 'triangulate'):
    sys.modules[name] = None
import check_scene, export_scene
from scene_pipeline.delivery import surface
assert export_scene.shore_tiles is surface.shore_tiles
assert check_scene.validate_surface is surface.validate_surface
assert callable(export_scene.pack) and callable(check_scene.verify)
"""
        subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=Path(__file__).resolve().parent,
            check=True,
            timeout=30,
        )

    def test_shared_vertex_across_tile_edge_ignores_placeholder(self):
        codes = np.ones((1, 126), "u1")
        codes[0, -1] = 4
        grid = dict(
            src=codes,
            w=np.zeros_like(codes),
            h=np.where(codes == 1, 5.0, 90.0),
            level=np.full(codes.shape, np.nan),
            cls=np.full_like(codes, 2),
        )
        heights = shared_heights(grid)
        self.assertEqual(heights.shape, (2, 127))
        np.testing.assert_array_equal(heights[:, -2:], [[5.0, 90.0], [5.0, 90.0]])
        left, right = surface_tiles(grid, heights)
        self.assertEqual((left.layer, right.layer), (3, 7))
        self.assertEqual((left.x, right.x), (0, 125))
        self.assertEqual((len(left.faces), len(right.faces)), (125, 1))
        for tile in (left, right):
            shared = tile.vertices[tile.vertices[:, 0] == 62.5]
            np.testing.assert_array_equal(shared, [[62.5, 0.0, 5.0], [62.5, 0.5, 5.0]])

    def test_distinct_water_levels_and_readback(self):
        codes = np.array([[2, 2, 4]], "u1")
        grid = dict(
            src=np.zeros_like(codes),
            w=codes,
            h=np.full(codes.shape, np.nan),
            level=np.array([[4.0, 1.0, 2.0]]),
            cls=np.full_like(codes, 6),
        )
        tiles = list(surface_tiles(grid, shared_heights(grid)))
        self.assertEqual([(t.layer, t.level_index) for t in tiles], [(6, 0), (6, 1), (8, 0)])
        checks = SurfaceChecks(grid)
        for tile, z in zip(tiles, [1.0, 4.0, 2.0]):
            self.assertTrue((tile.vertices[:, 2] == z).all())
            faces = tile.vertices[tile.faces[0, [[0, 1, 2], [2, 3, 0]]]]
            checks.record_top(tile.layer, tile.kind, len(tile.faces), tile.vertices, faces)
        checks.finish(0, 0)
        with self.assertRaisesRegex(AssertionError, "water level changed"):
            checks.record_top(tile.layer, tile.kind, 1, tile.vertices, faces + [0.0, 0.0, 1.0])

    def test_ground_height_uses_saved_diagonal(self):
        vertices = np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.0], [0.5, 0.5, 3.0], [0.0, 0.5, 1.0]])
        a = ground_sampler([vertices[[[0, 1, 2], [0, 2, 3]]]], (1, 2))
        b = ground_sampler([vertices[[[0, 1, 3], [1, 2, 3]]]], (1, 2))
        xy = np.array([0.25, 0.25])
        self.assertEqual((a(xy), b(xy)), (2.0, 1.0))
        self.assertIsNone(a(np.array([0.75, 0.25])))
        self.assertIsNone(a(np.array([-0.1, 0.25])))
