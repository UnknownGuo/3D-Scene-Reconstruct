"""Synthetic shoreline tests. Arrays are indexed by (north, east), in metres."""
import unittest

import numpy as np

import export_scene as exporter


class Shoreline(unittest.TestCase):
    def edge(self, direction=(1, 0), height=(1, 1), land=1, wet=2):
        dx, dy = direction
        src = np.zeros((3, 3), dtype="u1")
        water = np.zeros_like(src)
        src[1, 1] = land
        water[1 + dy, 1 + dx] = wet
        z = np.ones((4, 4))
        if dx:
            z[1:3, 1 + (dx > 0)] = height
        else:
            z[1 + (dy > 0), 1:3] = height
        a = dict(src=src, w=water, level=np.zeros_like(src, dtype="f"))
        return list(exporter.shore_tiles(a, z))

    def test_all_directions_and_height_orders(self):
        for direction in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for height in (1, -1):
                with self.subTest(direction=direction, height=height):
                    [(key, layer, src, f)] = self.edge(direction, (height, height))
                    self.assertEqual((layer, src), (4, "inferred"))
                    self.assertEqual(f.shape, (2, 3, 3))
                    n = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
                    np.testing.assert_array_equal(n[:, 2], 0)
                    np.testing.assert_array_equal((n[:, :2] @ direction) * height, 0.5)

    def test_contact_and_missing_neighbors(self):
        self.assertEqual(self.edge(height=(0, 0)), [])
        self.assertEqual(self.edge(land=0), [])
        self.assertEqual(self.edge(wet=0), [])
        for height in ((1, 0), (0, -1)):
            [(_, _, _, f)] = self.edge(height=height)
            self.assertEqual(f.shape, (1, 3, 3))
            self.assertEqual(np.linalg.norm(np.cross(f[0, 1] - f[0, 0], f[0, 2] - f[0, 0])), 0.5)

    def test_crossing_does_not_make_a_bow_tie(self):
        [(_, _, _, f)] = self.edge(height=(1, -1))
        n = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
        np.testing.assert_array_equal(np.sort(n[:, 0]), [-0.25, 0.25])
        self.assertTrue(((f == [1, 0.75, 0]).all(2)).any(1).all())

    def test_near_endpoint_crossing_is_rejected_before_mesh_creation(self):
        a = dict(src=np.array([[1, 0]]), w=np.array([[0, 2]]), level=np.full((1, 2), 100.0))
        z = np.full((2, 3), 99.0)
        z[0, 1] = 100.00001
        with self.assertRaisesRegex(ValueError, "degenerate shore"):
            list(exporter.shore_tiles(a, z))

    def test_placeholder_propagates_from_either_side(self):
        for land, water in ((1, 4), (4, 2), (4, 4)):
            [(_, layer, src, _)] = self.edge(land=land, wet=water)
            self.assertEqual((layer, src), (7, "placeholder"))

    def test_large_shore_keeps_object_face_limit_and_no_duplicates(self):
        rows = 8200
        src = np.tile([1, 0], (rows, 1))
        a = dict(src=src, w=2 * (1 - src), level=np.zeros_like(src))
        tiles = list(exporter.shore_tiles(a, np.ones((rows + 1, 3))))
        self.assertEqual(len(set(t[0] for t in tiles)), len(tiles))
        self.assertTrue(all(0 < len(t[3]) <= 16000 for t in tiles))
        self.assertEqual(sum(len(t[3]) for t in tiles), 2 * rows)


if __name__ == "__main__":
    unittest.main()
