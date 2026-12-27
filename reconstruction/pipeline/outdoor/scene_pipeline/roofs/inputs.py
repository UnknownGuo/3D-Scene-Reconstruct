"""Storage boundary shared by the inspection and section assessment commands."""

import numpy as np

from coreio import load


def read_layers(root, *, arrays):
    folder = root / "assembly"
    return tuple(arrays(folder / (name + ".npz")) for name in ("grid", "plane", "land"))


def read_points(root):
    points = np.load(root / "geometry/points.npy", mmap_mode="r")
    origin = np.array(load(root / "geometry/extent.json")["bounds"])[[0, 2]]
    return points, origin
