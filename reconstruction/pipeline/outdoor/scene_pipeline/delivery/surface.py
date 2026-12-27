"""Shared land, vegetation and water geometry. Arrays use north/east indexing in metres."""

from typing import NamedTuple

import numpy as np


# (viewport layer, object class, land.npz source code, evidence label)
SURFACE_LAYERS = (
    (3, "terrain", 1, "observed"),
    (4, "terrain", 2, "inferred"),
    (5, "vegetation", 3, "visible_veg"),
    (7, "terrain", 4, "placeholder"),
    (6, "water", 2, "inferred"),
    (8, "water", 4, "placeholder"),
)
TILE_SIZE = 125  # 125 x 125 quads stay below the 16,000 polygon limit.


class SurfaceTile(NamedTuple):
    layer: int
    kind: str
    source: str
    level_index: int
    x: int
    y: int
    vertices: np.ndarray
    faces: np.ndarray
    material: int | np.ndarray


def validate_surface(a):
    """Reject malformed land.npz before any cells can be skipped by the layer loop."""
    shape = a["h"].shape
    if len(shape) != 2:
        raise ValueError(f"land.npz h shape {shape} must be two-dimensional")
    for name in ("src", "w", "level", "cls"):
        if a[name].shape != shape:
            raise ValueError(f"land.npz {name} shape {a[name].shape} differs from h {shape}")
    for name, codes in (("src", (0, 1, 2, 3, 4)), ("w", (0, 2, 4))):
        invalid = ~np.isin(a[name], codes)
        if invalid.any():
            raise ValueError(f"land.npz {name} unsupported code in {invalid.sum()} cells")
    land = a["src"] > 0
    water = a["w"] > 0
    overlap = np.count_nonzero(land & water)
    if overlap:
        raise ValueError(f"land.npz land/water overlap in {overlap} cells")
    for name, active in (("h", land), ("level", water)):
        invalid = np.count_nonzero(active & ~np.isfinite(a[name]))
        if invalid:
            raise ValueError(f"land.npz {name} nonfinite in {invalid} active cells")


def shore_tiles(a, z):
    """Close each shared land/water edge once. Leave empty cells and the perimeter open."""
    src, wet, level = a["src"], a["w"], a["level"]
    h, w = src.shape
    index = 0
    # Neighbor offset and first endpoint, traversed counterclockwise around land.
    for dx, dy, ox, oy in ((1, 0, 1, 0), (0, 1, 1, 1), (-1, 0, 0, 1), (0, -1, 0, 0)):
        y0, y1 = max(0, -dy), min(h, h - dy)
        x0, x1 = max(0, -dx), min(w, w - dx)
        j, i = np.nonzero((src[y0:y1, x0:x1] > 0) & (wet[y0 + dy : y1 + dy, x0 + dx : x1 + dx] > 0))
        # At most two triangles per edge; respect the existing 16,000-face object limit.
        for start in range(0, len(i), 8000):
            y = j[start : start + 8000] + y0
            x = i[start : start + 8000] + x0
            temporary = (src[y, x] == 4) | (wet[y + dy, x + dx] == 4)
            for layer, status, mask in ((4, "inferred", ~temporary), (7, "placeholder", temporary)):
                if not mask.any():
                    continue
                u, v = x[mask] + ox, y[mask] + oy
                # Use the actual Blender float32 endpoint heights before testing equality.
                p = np.c_[u * 0.5, v * 0.5, z[v, u].astype("f")]
                q = np.c_[(u - dy) * 0.5, (v + dx) * 0.5, z[v + dx, u - dy].astype("f")]
                r, t = p.copy(), q.copy()
                r[:, 2] = t[:, 2] = level[y[mask] + dy, x[mask] + dx].astype("f")
                d0, d1 = p[:, 2] - r[:, 2], q[:, 2] - t[:, 2]
                left = np.stack([q, p, r], axis=1)
                right = np.stack([q, r, t], axis=1)
                # If the bank crosses the water plane, split at the crossing, not a diagonal.
                cross = d0 * d1 < 0
                if cross.any():
                    factor = d0[cross] / (d0[cross] - d1[cross])
                    cut = r[cross] + factor[:, None] * (t[cross] - r[cross])
                    left[cross, 0] = right[cross, 1] = cut
                faces = np.concatenate([left[d0 != 0], right[d1 != 0]]).astype("f")
                if len(faces):
                    # Apply the existing reopen check to Blender's actual vertex precision.
                    v = faces.astype("d")
                    normals = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
                    if not np.isfinite(v).all() or (np.linalg.norm(normals, axis=1) < 1e-9).any():
                        raise ValueError(f"degenerate shore geometry in tile {index}")
                    yield f"shore_{index:06d}", layer, status, faces
                    index += 1


def _pool(values):
    padded = np.pad(values, 1)
    return padded[:-1, :-1] + padded[:-1, 1:] + padded[1:, :-1] + padded[1:, 1:]


def shared_heights(surface):
    """Keep the same vertex height across tile edges. Placeholders are a last resort."""

    def corners(mask):
        return _pool(np.where(mask, surface["h"], 0)), _pool(mask.astype(float))

    total, count = corners(np.isin(surface["src"], [1, 2, 3]))
    fallback, available = corners(surface["src"] > 0)
    return np.where(count > 0, total / np.maximum(1, count), fallback / np.maximum(1, available))


def surface_tiles(surface, heights):
    """Yield top faces in the original order, per layer and distinct water level."""
    height, width = surface["h"].shape
    for layer, kind, code, source in SURFACE_LAYERS:
        water = kind == "water"
        selected = surface["w" if water else "src"] == code
        levels = np.unique(surface["level"][selected]) if water else [None]
        for level_index, level in enumerate(levels):
            for y in range(0, height, TILE_SIZE):
                for x in range(0, width, TILE_SIZE):
                    view = np.s_[y : y + TILE_SIZE, x : x + TILE_SIZE]
                    mask = selected[view]
                    if water:
                        mask = mask & (surface["level"][view] == level)
                    rows, cols = np.where(mask)
                    if not len(cols):
                        continue
                    rows += y
                    cols += x
                    first = rows * (width + 1) + cols
                    quads = np.stack([first, first + 1, first + width + 2, first + width + 1], 1)
                    indices, faces = np.unique(quads, return_inverse=True)
                    z = np.full(len(indices), level) if water else heights.ravel()[indices]
                    vertices = np.c_[indices % (width + 1) * 0.5, indices // (width + 1) * 0.5, z]
                    material = 6 if water else surface["cls"][rows, cols]
                    yield SurfaceTile(
                        layer,
                        kind,
                        source,
                        level_index,
                        x,
                        y,
                        vertices,
                        faces.reshape(-1, 4),
                        material,
                    )
