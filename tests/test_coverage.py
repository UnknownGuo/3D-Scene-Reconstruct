#!/usr/bin/env python3
"""T06 regression: footprint, core AOI, direction counts."""
import math
import os
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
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
        if isinstance(image, str):
            image = next(v for v in self.images.values() if v["name"] == image)
        return {"model": "PINHOLE", "params": (800.0, 800.0, 500.0, 500.0),
                "width": 1000, "height": 1000}

    def pose(self, image):
        if isinstance(image, str):
            image = next(v for v in self.images.values() if v["name"] == image)
        return self._poses[image["image_id"]]


def _frames(n=7):
    specs = [("f1", 260, 0, 50, 0), ("f2", 340, 0, 50, 0),
             ("f3", 300, -40, 50, 0), ("f4", 300, 40, 50, 0),
             ("f5", 280, 30, 50, math.pi), ("f6", 320, -30, 50, math.pi),
             ("f7", 300, 0, 50, math.pi)]
    frames = []
    manifest = {}
    for i, (name, x, y, z, a) in enumerate(specs, start=1):
        frames.append({"global_index": i, "filename": name + ".JPG",
                       "image_id": i, "split": "train", "region": "A"})
        manifest[i] = {"global_index": i, "x": x, "y": y, "z": z}
    return FakeModel(specs), frames, manifest


def test_core_and_effective_area():
    model, frames, manifest = _frames()
    with tempfile.TemporaryDirectory() as td:
        s = coverage.analyze(model, frames, manifest, td, ground_z=0.0, step=2.0)
        assert s["core_area_m2"] == 60000.0, s
        assert s["train_frames"] == 7 and s["selected_train_frames"] >= 1, s
        assert s["E_geometry_core_area_m2"] > 0, s
        assert s["E_geometry_area_m2"] >= s["E_geometry_core_area_m2"], s
        assert (s["E_geometry_core_area_m2"] + s["E_geometry_outside_core_area_m2"]
                == s["E_geometry_area_m2"]), s
        assert os.path.exists(os.path.join(td, "aoi.geojson"))
        assert os.path.exists(os.path.join(td, "coverage.csv"))
        assert os.path.exists(os.path.join(td, "selected_train.csv"))
        print("PASS core_effective", s)


def test_camera_behind_ground_has_no_footprint():
    specs = [("behind", 300, 0, -50, 0)]
    model = FakeModel(specs)
    image = model.images[1]
    assert coverage.camera_footprint(model, image, ground_z=0.0) is None
    print("PASS behind_ground")


def test_azimuth_direction_changes():
    assert coverage.azimuth_bin(np.array([1.0, 0.0])) != coverage.azimuth_bin(np.array([-1.0, 0.0]))
    print("PASS azimuth")


if __name__ == "__main__":
    test_core_and_effective_area()
    test_camera_behind_ground_has_no_footprint()
    test_azimuth_direction_changes()
    print("ALL_PASS")
