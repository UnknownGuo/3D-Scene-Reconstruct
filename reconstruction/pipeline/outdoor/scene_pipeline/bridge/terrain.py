"""Recover one welded ground from reopened tiles without choosing a new quad diagonal."""

from collections import Counter

import numpy as np

from coreio import require

from ..delivery.surface import (
    shared_heights,
    shore_tiles,
    surface_tiles,
    validate_surface,
)
from ..welded.exchange import EV, MAT, put

# Outdoor macro classes 0..7. Unclassified cells have a documented dry-soil proxy.
MATERIALS = ("soil_dry", "concrete", "asphalt", "canopy", "grass", "soil_dry", "water", "metal")
CODES = np.array([MAT.index(name) for name in MATERIALS], "u1")
EVIDENCE = {
    3: "observed",
    4: "inferred",
    5: "observed",
    6: "inferred",
    7: "placeholder",
    8: "placeholder",
    11: "inferred",
    12: "placeholder",
}


def _triangles(tile, xyz):
    """Blender emits two consecutive loop triangles per quad, in polygon order."""
    quads = tile.faces
    require(len(xyz) == 2 * len(quads), "tile face count")
    xy = xyz.reshape(-1, 6, 3)[:, :, :2]
    relative = (xy - tile.vertices[quads[:, 0], None, :2]) * 2
    require(((relative == 0) | (relative == 1)).all(), "tile corners")
    x, y = relative.astype(np.int32).transpose(2, 0, 1)
    corners = (2 * y + (x ^ y)).reshape(-1, 3)
    require(
        (((np.roll(corners, -1, axis=1) - corners) % 4).sum(axis=1) == 4).all()
        and (np.diff(np.sort(corners, axis=1), axis=1) > 0).all(),
        "tile winding",
    )
    # Opposite omitted corners identify the only two valid tessellations.
    omitted = (6 - corners.sum(1)).reshape(-1, 2)
    require((np.abs(omitted[:, 0] - omitted[:, 1]) == 2).all(), "tile overlap")
    f = np.take_along_axis(quads, corners.reshape(-1, 6), axis=1).reshape(-1, 3)
    require(np.array_equal(tile.vertices.astype("f")[f], xyz), "tile height mismatch")
    return f


def write_terrain(inputs, land, render, source_sha):
    validate_surface(land)
    z = shared_heights(land)
    counts = Counter()
    vertices, faces, materials, groups, evidence = [], [], [], [], []
    total = 0

    def append(v, f, mat, group):
        nonlocal total
        vertices.append(v.astype("f", copy=False))
        faces.append((f + total).astype("i"))
        total += len(v)
        materials.append(mat)
        groups.append(np.full(len(f), group, "i"))
        evidence.append(np.full(len(f), EV.index(EVIDENCE[group]), "u1"))

    for tile in surface_tiles(land, z):
        key = f"{tile.layer + 1:02}_{tile.level_index:02}_{tile.y:03}_{tile.x:03}"
        xyz = render.take(key, tile.layer)
        f = _triangles(tile, xyz)
        labels = np.broadcast_to(tile.material, len(tile.faces))
        require(
            labels.dtype.kind in "iu" and labels.min() >= 0 and labels.max() < len(CODES),
            "invalid surface class",
        )
        append(tile.vertices, f, np.repeat(CODES[labels], 2), tile.layer)
        counts[tile.kind] += len(tile.faces)
    for key, layer, _, expected in shore_tiles(land, z):
        xyz = render.take(key, layer)
        require(np.array_equal(xyz, expected), "shore mismatch")
        v, idx = np.unique(xyz.reshape(-1, 3), axis=0, return_inverse=True)
        append(
            v,
            idx.reshape(-1, 3),
            np.full(len(xyz), MAT.index("soil_wet"), "u1"),
            11 if layer == 4 else 12,
        )
        counts["shore"] += len(xyz)
    require(vertices, "missing terrain")
    # Merge compact tile vertex lists, not a three-vertices-per-triangle expansion.
    v, inv = np.unique(np.concatenate(vertices), axis=0, return_inverse=True)
    f = inv.astype("i").ravel()[np.concatenate(faces)]
    meta = {
        "source_sha256": source_sha,
        "method": "Outdoor reopened surface tiles",
        "material_basis": "Macro-class equivalent. Unclassified uses dry soil. Shore uses wet soil.",
        "macro_materials": MATERIALS,
        "source_key": "land.npz",
        "group_names": {
            3: "observed land",
            4: "inferred land",
            5: "visible vegetation",
            6: "water",
            7: "placeholder land",
            8: "placeholder water",
            11: "shore",
            12: "placeholder shore",
        },
    }
    path = put(
        inputs.terrain,
        inputs.site,
        "Terrain",
        "terrain",
        v,
        f,
        np.concatenate(materials),
        np.concatenate(evidence),
        np.concatenate(groups),
        meta,
    )
    return path, counts, len(f)
