#!/usr/bin/env python3
"""R11: rotation in place adds no direction; opposite baseline does."""
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
import coverage  # noqa: E402


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


class FakeModel:
    def __init__(self, specs):
        self.images = {}
        self._poses = {}
        for i, (name, x, y, z, angle) in enumerate(specs, start=1):
            self.images[i] = {"image_id": i, "name": name, "camera_id": 1}
            R = rot_z(angle) @ np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
            C = np.array([x, y, z], float)
            self._poses[i] = (R, -R @ C, C)

    def camera_for_image(self, image):
        return {"model": "PINHOLE", "params": (800.0, 800.0, 500.0, 500.0),
                "width": 1000, "height": 1000}

    def pose(self, image):
        return self._poses[image["image_id"]]


def test_rotation_in_place_adds_no_direction():
    specs = [(f"r{i}", 300, 0, 50, i * math.pi / 6) for i in range(6)]
    specs.append(("opposite", 340, 0, 50, math.pi))
    frames = [{"global_index": i + 1, "filename": s[0], "image_id": i + 1,
               "split": "train", "region": "A"} for i, s in enumerate(specs)]
    model = FakeModel(specs)
    x0, y0, step = 150.0, -100.0, 2.0
    nx, ny = int((450 - x0) / step), int((100 - y0) / step)
    E, rows, dirs = coverage.direction_support(
        model, frames, x0, y0, step, (ny, nx), 0.0, use="geometry")
    ix = int((320 - x0) / step); iy = int((0 - y0) / step)
    assert dirs[iy, ix] == 2, ("six yaw-only views must not add directions",
                               int(dirs[iy, ix]))
    assert int(E[iy, ix]) == 1, "two opposite baselines must make the cell effective"
    print("PASS rotation_in_place dirs=", int(dirs[iy, ix]))


def test_e_split_sums():
    specs = [("a", 260, 0, 50, 0), ("b", 340, 0, 50, 0), ("c", 300, -40, 50, 0),
             ("d", 300, 40, 50, 0)]
    frames = [{"global_index": i + 1, "filename": s[0], "image_id": i + 1,
               "split": "train" if i < 3 else "val", "region": "A"}
              for i, s in enumerate(specs)]
    model = FakeModel(specs)
    manifest = {i + 1: {"x": s[1], "y": s[2], "z": s[3]} for i, s in enumerate(specs)}
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        s = coverage.analyze(model, frames, manifest, td, ground_z=0.0, step=2.0)
    assert (s["E_geometry_core_area_m2"] + s["E_geometry_outside_core_area_m2"]
            == s["E_geometry_area_m2"]), s
    assert s["E_semantic_frames"] == 3 and s["E_geometry_frames"] == 4, s
    print("PASS e_split", s["E_geometry_frames"], s["E_semantic_frames"])


if __name__ == "__main__":
    test_rotation_in_place_adds_no_direction()
    test_e_split_sums()
    print("ALL_PASS")
