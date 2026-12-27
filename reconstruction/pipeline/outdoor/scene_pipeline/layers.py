"""Shared grid/plane/land loading order and the invariant for writing material labels."""

import numpy as np

from coreio import require


def read_layers(folder, arrays):
    return tuple(arrays(folder / (name + ".npz")) for name in ("grid", "plane", "land"))


def assign_materials(scene, out, land, grid, materials, *, error="material changed height"):
    """The legacy writer uses scene.out. Restore it even when a vote fails."""
    before = land["h"].copy()
    previous = scene.out
    scene.out = out
    try:
        materials(scene, land, grid)
    finally:
        scene.out = previous
    require(np.array_equal(before, land["h"], equal_nan=True), error)
