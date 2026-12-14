import importlib.util
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scratch/m3/rf/prepare_flights.py"
spec = importlib.util.spec_from_file_location("prepare_flights", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class FlightGeometryTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((8, 8), dtype=bool)
        self.grid = {"x0": 0.0, "y0": 0.0, "step": 1.0}

    def test_inside_cell(self):
        self.assertTrue(mod.inside(self.mask, self.grid, 2.2, 3.4))
        self.assertFalse(mod.inside(self.mask, self.grid, -0.01, 2.0))
        self.assertFalse(mod.inside(self.mask, self.grid, 8.0, 2.0))

    def test_segment_checks_interior_not_only_endpoints(self):
        self.mask[3, 3] = False
        self.assertTrue(mod.inside(self.mask, self.grid, 1.2, 3.2))
        self.assertTrue(mod.inside(self.mask, self.grid, 5.2, 3.2))
        self.assertFalse(mod.seg_inside(self.mask, self.grid, (1.2, 3.2), (5.2, 3.2)))

    def test_segment_inside(self):
        self.assertTrue(mod.seg_inside(self.mask, self.grid, (1.1, 1.1), (6.1, 6.1)))

    def test_fixed_chronological_split_has_guard(self):
        labels = mod.split(list(range(20)), 0.2, 2)
        self.assertEqual(labels[:14], ["development"] * 14)
        self.assertEqual(labels[14:18], ["guard"] * 4)
        self.assertEqual(labels[18:], ["frozen_test"] * 2)


if __name__ == "__main__":
    unittest.main()
