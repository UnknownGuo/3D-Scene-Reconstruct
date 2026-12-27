"""Synthetic land.npz contract checks. No Blender or survey files required."""
import unittest

import numpy as np

import export_scene


class SurfaceContract(unittest.TestCase):
    def setUp(self):
        self.grid = {
            "src": np.array([[1, 2, 3, 4], [0, 0, 0, 0]], dtype="u1"),
            "w": np.array([[0, 0, 0, 0], [2, 4, 0, 0]], dtype="u1"),
            "h": np.array([[0, 1, 2, 3], [np.nan] * 4], dtype="f"),
            "level": np.array([[np.nan] * 4, [0, -1, np.nan, np.nan]], dtype="f"),
            "cls": np.array([[0, 2, 4, 5], [6, 6, 0, 0]], dtype="u1"),
        }

    def test_valid_including_unknown_cells(self):
        before = {key: value.copy() for key, value in self.grid.items()}
        export_scene.validate_surface(self.grid)
        for key, value in before.items():
            np.testing.assert_array_equal(self.grid[key], value)

    def test_unsupported_codes(self):
        for key, index, code in (("src", (0, 0), 5), ("w", (1, 0), 3)):
            with self.subTest(key=key):
                bad = self.grid[key].copy()
                bad[index] = code
                with self.assertRaisesRegex(ValueError, key):
                    export_scene.validate_surface({**self.grid, key: bad})

    def test_overlap(self):
        self.grid["w"][0, 1] = 2
        self.grid["level"][0, 1] = 0
        with self.assertRaisesRegex(ValueError, "overlap"):
            export_scene.validate_surface(self.grid)

    def test_active_heights(self):
        for key, index in (("h", (0, 0)), ("level", (1, 1))):
            for value in (np.nan, np.inf, -np.inf):
                with self.subTest(key=key, value=value):
                    bad = self.grid[key].copy()
                    bad[index] = value
                    with self.assertRaisesRegex(ValueError, key):
                        export_scene.validate_surface({**self.grid, key: bad})

    def test_misaligned_arrays(self):
        for key, value in self.grid.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "shape"):
                export_scene.validate_surface({**self.grid, key: value[:1]})

    def test_invalid_grid_rank(self):
        for value in (self.grid["h"].ravel(), self.grid["h"][:, :, None]):
            with self.subTest(shape=value.shape), self.assertRaisesRegex(ValueError, "shape"):
                export_scene.validate_surface({**self.grid, "h": value})


if __name__ == "__main__":
    unittest.main()
