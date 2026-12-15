"""Single-layer terrain hypothesis under verified woody canopy only.

Reject whole half-metre tiles whose footprint intersects the bounding box
of even one source triangle low enough to overlap a proposed tile. This is
a conservative disjointness proof, not a search for holes to bridge.
"""

import numpy as np
from scipy import ndimage as nd

from scratch.m3.refine.terrain_grid import xy_of


def corners(z):
    sums = np.zeros((z.shape[0] + 1, z.shape[1] + 1), np.float64)
    count = np.zeros_like(sums)
    valid = np.isfinite(z)
    for i in (0, 1):
        for j in (0, 1):
            sl = np.s_[i : i + z.shape[0], j : j + z.shape[1]]
            sums[sl] += np.where(valid, z, 0)
            count[sl] += valid
    out = sums / np.maximum(1, count)
    out[count < 4] = np.nan
    return out


def lower_limits(v, f, g, active):
    """Conservative minimum Z of any overlapping source-triangle bounding box."""
    ny, nx = g["ny"], g["nx"]
    if active.shape != (ny, nx):
        raise ValueError("wrong target dimensions")
    out = np.full((ny, nx), np.inf, np.float32)
    if not active.any():
        return out
    y, x = np.nonzero(active)
    for start in range(0, len(f), 125000):
        tri = v[f[start : start + 125000]]
        low = tri.min(1)
        high = tri.max(1)
        x0 = np.floor((low[:, 0].astype(float) - g["x0"] - 0.001) / g["step"]).astype(
            int
        )
        y0 = np.floor((low[:, 1].astype(float) - g["y0"] - 0.001) / g["step"]).astype(
            int
        )
        x1 = np.floor((high[:, 0].astype(float) - g["x0"] + 0.001) / g["step"]).astype(
            int
        )
        y1 = np.floor((high[:, 1].astype(float) - g["y0"] + 0.001) / g["step"]).astype(
            int
        )
        inside = (x0 <= x.max()) & (y0 <= y.max()) & (x1 >= x.min()) & (y1 >= y.min())
        x0 = np.maximum(x0[inside], 0)
        y0 = np.maximum(y0[inside], 0)
        x1 = np.minimum(x1[inside], nx - 1)
        y1 = np.minimum(y1[inside], ny - 1)
        dx, dy = x1 - x0 + 1, y1 - y0 + 1
        size = dx * dy
        z = low[inside, 2]
        small = size <= 128
        for j in np.flatnonzero(~small):
            a = out[y0[j] : y1[j] + 1, x0[j] : x1[j] + 1]
            np.minimum(a, z[j], out=a)
        if not small.any():
            continue
        ids = np.repeat(np.flatnonzero(small), size[small])
        prefix = np.cumsum(size[small]) - size[small]
        flat = np.arange(len(ids)) - np.repeat(prefix, size[small])
        b, a = np.divmod(flat, dx[ids])
        np.minimum.at(out, (y0[ids] + b, x0[ids] + a), z[ids])
    return out


def tile_mesh(node_z, mask, grid):
    if (
        mask.shape != (grid["ny"], grid["nx"])
        or tuple(np.array(mask.shape) + 1) != node_z.shape
    ):
        raise ValueError("inconsistent grid")
    y, x = np.nonzero(mask)
    n = node_z.shape[1]
    start = y * n + x
    # NE diagonal. Both triangles oriented up, neighbour cells share indices.
    quads = start[:, None] + np.array([0, 1, n + 1, n])
    ids, remap = np.unique(quads.ravel(), return_inverse=True)
    p = xy_of(ids, dict(grid, nx=n)) - grid["step"] * 0.5
    v = np.column_stack((p, node_z.ravel()[ids])).astype("f")
    f = remap.reshape(-1, 4)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    if not np.isfinite(v).all():
        raise ValueError("nonfinite tile corner")
    return v, f


def build(bundle, g, survey, wood, opts):
    face = survey["face"]
    canopy = (face >= 0) & wood[face.clip(min=0)]
    z = survey["terrain"]
    near = survey["nearest"]
    core = (
        canopy
        & np.isfinite(z)
        & ~survey["observed_ground"]
        & (survey["top"] - z >= opts["min_clear_m"])
        & (near <= opts["max_nearest_m"])
        & (survey["spread"] <= opts["max_spread_m"])
    )
    nodes = corners(z)
    high = nd.maximum_filter(np.nan_to_num(nodes, nan=np.inf), size=2)[1:, 1:]
    low = nd.minimum_filter(np.nan_to_num(nodes, nan=-np.inf), size=2)[1:, 1:]
    core &= np.isfinite(high) & np.isfinite(low) & ((high - low) <= opts["max_step_m"])
    source_low = lower_limits(bundle.v, bundle.f, g, core)
    safe = core & np.isfinite(source_low) & (source_low > high + opts["separation_m"])
    connected, n = nd.label(safe)
    ok = (
        np.bincount(connected.ravel(), minlength=n + 1) * g["step"] ** 2
        >= opts["minimum_m2"]
    )
    ok[0] = False
    mask = ok[connected]
    v, f = tile_mesh(nodes, mask, g)
    gap = source_low[mask] - high[mask]
    return (
        v,
        f,
        mask,
        dict(
            proposed_tiles=int(core.sum()),
            disjoint_tiles=int(safe.sum()),
            kept_tiles=int(mask.sum()),
            area_m2=float(mask.sum() * g["step"] ** 2),
            min_separation_m=float(gap.min()) if len(gap) else None,
            evidence="inferred_pavement_under_canopy",
        ),
    )
