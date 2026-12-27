"""Storage boundary shared by the inspection and section assessment commands."""

import numpy as np

from coreio import load
from ..layers import read_layers as read_assembly_layers


def read_layers(root, *, arrays):
    return read_assembly_layers(root / "assembly", arrays)


def read_points(root):
    points = np.load(root / "geometry/points.npy", mmap_mode="r")
    origin = np.array(load(root / "geometry/extent.json")["bounds"])[[0, 2]]
    return points, origin
