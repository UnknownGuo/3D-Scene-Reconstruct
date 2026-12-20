"""Terrain retains exactly the selected grid cells. No tile rectangle, hole filling or broad base.
Edges of adjacent quad sizes are subdivided identically so every tile shares the same seam geometry."""

from collections import Counter

import numpy as np
import shapely as sh
from scipy import ndimage as ndi
from shapely.geometry import shape

from common import Scene, base, ensure, groupfile, nearest, png, read


def interior(grid, polys):
    m = np.zeros(grid.shape, bool)
    for poly in polys:
        x0, y0, x1, y1 = poly.bounds
        a, b = grid.rc([[x0, y0], [x1, y1]])
        r, c = np.maximum(a, 0)
        t, u = np.minimum(b + 1, grid.shape)
        if t <= r or u <= c:
            continue
        rows, cols = np.mgrid[r:t, c:u]
        xy = grid.xy(rows, cols)
        m[r:t, c:u] |= sh.contains_xy(poly, xy[..., 0], xy[..., 1])
    return m


def surface(s, g, d):
    building = interior(g, [shape(x["poly"]) for x in read(s.work / "footprints.json")])
    grd = dict(np.load(s.work / "grade.npz"))
    n = grd["n"]
    h = d["height"]
    label = d["label"]
    up = d["up"]
    v = d["valid"] & ~building
    low = v & (h >= -2.25) & (h <= 1.28)
    base = v & ((n > 0) | low)
    known = np.isin(label, (2, 4, 5, 6))
    # Observe a surface at the same position. Model its elevation under occlusion only near ground evidence.
    cover = (label == 3) | (label == 7) | (np.load(s.work / "leaf.npz")["count"] > 2)
    stable = v & known & (up > 0.76) & (h >= -2.5) & (h < 1.78)
    supported = base | stable
    distance = ndi.distance_transform_edt(~supported) * g.s
    near = (
        v
        & ~supported
        & (distance <= np.where(cover, 3.4, 1.6))
        & (h > -0.15)
        & (h < np.where(cover, 21.0, 4.8))
    )
    domain = supported | near
    obs = domain & known & (low | stable)
    obs |= domain & (label == 6) & (h < 1.2)
    # Pool only ground evidence. Local vote suppresses colour speckle while major banks remain.
    scores = np.stack(
        [ndi.gaussian_filter((obs & (label == k)).astype("f"), 0.82 / g.s) for k in [2, 4, 5, 6]]
    )
    classes = np.array([2, 4, 5, 6], "u1")
    agree = classes[scores.argmax(0)]
    conf = scores.max(0)
    direct = obs & (conf > 0.18)
    direct |= (label == 6) & obs
    pred = np.where(
        (label == 6) & obs, 6, np.where((label == agree) | ((conf < 0.46) & obs), label, agree)
    ).astype("u1")
    if direct.any():
        nn, dist = nearest(pred, direct)
        dist *= g.s
        possible = domain & ~direct & (dist <= np.where(cover, 6.0, 3.0))
        # Never extend the water class beyond actual water support.
        possible &= (nn != 6) | (label == 6)
        col = np.where(direct, pred, np.where(possible, nn, 0)).astype("u1")
    else:
        col = np.zeros(g.shape, "u1")
        possible = np.zeros(g.shape, bool)
    col[~domain] = 255
    # Supported height corrections use low top surfaces and near-grade points, never canopy heights.
    z0 = d["terrain"]
    z = np.where(n > 0, grd["z"], z0)
    direct_z = obs & (abs(h) < 1.15) & (n == 0) & (up > 0.7)
    z = np.where(direct_z, d["top"], z)
    grade = z0 + 0.38 * ndi.gaussian_filter(
        np.where(domain, np.clip(z - z0, -0.58, 0.58), 0), 0.57 / g.s
    )
    # A common height field supports all object bases; no missing cell is exported.
    fields = dict(
        cat=col,
        domain=domain,
        low=base,
        observed_class=direct,
        estimated_class=possible,
        raw_support=supported,
        under=near,
        building=building,
        grade=grade,
    )
    np.savez(s.work / "ground.npz", **fields)
    print(
        "ground m²",
        domain.sum() * g.s**2,
        "direct",
        supported.sum() * g.s**2,
        "under",
        near.sum() * g.s**2,
        "excluded buildings",
        building.sum() * g.s**2,
    )
    print(
        "surface by label",
        dict(
            Counter(
                {int(k): int(v) * g.s**2 for k, v in zip(*np.unique(col[domain], return_counts=True))}
            )
        ),
    )
    p = np.array(s.evidence()["colors"], "u1")
    col_rgb = p[np.where(domain, col, 0)]
    col_rgb[~domain] = [244, 248, 249]
    col_rgb[building] = p[1]
    png(s.work / "ground.png", col_rgb[::-1])
    return fields


def blocks(cat, g, tile, grade, max_side=16):
    h, w = cat.shape
    inc = np.zeros_like(cat, bool)
    corners = np.zeros((h + 1, w + 1), bool)
    items = []
    cols = np.floor((g.origin[0] + (np.arange(w) + 0.5) * g.s) / tile)
    rows = np.floor((g.origin[1] + (np.arange(h) + 0.5) * g.s) / tile)
    step = max_side
    while step:
        u = h // step
        t = w // step
        if not (u and t):
            step //= 2
            continue
        a = np.s_[: u * step, : t * step]
        b = (u, step, t, step)
        vals = cat[a].reshape(b)
        lo = vals.min(axis=(1, 3))
        hi = vals.max(axis=(1, 3))
        ok = (lo == hi) & (lo != 255) & ~inc[a].reshape(b).any(axis=(1, 3))
        if step > 1:
            ok &= (cols[: t * step : step] == cols[step - 1 : t * step : step])[None, :] & (
                rows[: u * step : step] == rows[step - 1 : u * step : step]
            )[:, None]
            z = grade[a].reshape(b)
            ok &= np.ptp(z, axis=(1, 3)) < (0.20 + 0.025 * step * g.s)
        r, c = np.nonzero(ok)
        k = lo[r, c]
        inc[a] |= ok.repeat(step, 0).repeat(step, 1)
        r = r * step
        c = c * step
        for dr, dc in ((0, 0), (0, step), (step, step), (step, 0)):
            corners[r + dr, c + dc] = True
        items.append((step, r, c, k))
        step //= 2
    ensure((inc == (cat != 255)).all(), "partition gap")
    return items, corners


def mesh(g, fields, tile):
    items, corners = blocks(fields["cat"], g, tile, fields["grade"])
    nx = g.w + 1
    # For uniform squares use two triangles. Split every mixed-resolution edge into shared subedges.
    allfaces = []
    codes = []

    for s, r, c, k in items:
        if not len(k):
            continue
        start = r * nx + c
        ij = np.arange(s)
        outline = np.concatenate([ij, s + ij * nx, s * nx + s - ij, (s - ij) * nx], axis=0)
        poly = start[:, None] + outline
        on = corners.ravel()[poly]
        split = on.sum(axis=1) > 4
        q = poly[~split, ::s]
        if len(q):
            allfaces.append(np.stack([q[:, [0, 1, 2]], q[:, [2, 3, 0]]], axis=1).reshape(-1, 3))
            codes.append(np.repeat(k[~split], 2))
        if split.any():
            # A fan through the exact existing grid vertex in the middle prevents T-junction cracks.
            ensure(s >= 2 and s % 2 == 0, "cannot split at a subcell")
            a, b = np.nonzero(on[split])
            mat = poly[split]
            u = mat[a, b]
            e = np.roll(u, -1)
            first = np.r_[0, np.where(np.diff(a))[0] + 1]
            end = np.r_[first[1:] - 1, len(a) - 1]
            e[end] = u[first]
            mid = (start[split] + s // 2 * (nx + 1))[a]
            allfaces.append(np.stack([u, e, mid], axis=1))
            codes.append(k[split][a])
    if not allfaces:
        return
    f = np.vstack(allfaces)
    code = np.concatenate(codes)
    yi, xi = np.divmod(f, nx)
    ctr = g.origin + g.s * np.stack([xi.mean(1), yi.mean(1)], 1)
    # A triangle can touch a tile seam; use its parent cell centre for ownership.
    idx = np.floor((g.origin + (np.floor((ctr - g.origin) / g.s) + 0.5) * g.s) / tile).astype("i")
    order = np.lexsort((code, idx[:, 1], idx[:, 0]))
    q = np.column_stack([idx, code])[order]
    off = np.r_[0, np.nonzero((q[1:] != q[:-1]).any(1))[0] + 1, len(q)]
    for j, (i, i1) in enumerate(zip(off[:-1], off[1:])):
        sub = order[i:i1]
        verts, f_local = np.unique(f[sub], return_inverse=True)
        v, u = np.divmod(verts, nx)
        xy = np.stack([u, v], 1) * g.s + g.origin
        z = g.bilinear(fields["grade"], xy)
        a = xy.mean(0)
        name = "_".join("%+03d" % k for k in q[i, :2])
        value = int(q[i, 2])
        area = (
            0.5
            * g.s**2
            * np.abs(
                (xi[sub, 1] - xi[sub, 0]) * (yi[sub, 2] - yi[sub, 0])
                - (xi[sub, 2] - xi[sub, 0]) * (yi[sub, 1] - yi[sub, 0])
            ).sum()
        )
        yield (
            dict(id="G%04d" % (j + 1), cat=value, tile=name, xy=a, area=area),
            np.c_[xy, z],
            f_local.reshape(-1, 3),
            None,
        )


def build(s):
    g, d = base(s)
    fields = surface(s, g, d)
    groupfile(s, "terrain", mesh(g, fields, s.config["tile_m"]))
    a = read(s.work / "terrain.json")
    ensure(abs(sum(t["area"] for t in a) - fields["domain"].sum() * g.s**2) < 0.001, "ground areas")


if __name__ == "__main__":
    build(Scene())
