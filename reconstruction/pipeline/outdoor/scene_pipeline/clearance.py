"""Signed vertical tire clearance on the actual triangulation, in scene metres.

Readback and welded export run in the regular geometry environment. No dependency
on extra packages inside Blender. Point contacts remain a separate diagnostic.
"""
import numpy as np
import shapely as sh

from coreio import require
from .delivery.surface import SURFACE_LAYERS

# Memory bound for traversal, independent of the resolution/extent of a scene.
BLOCK = 16384
LAND = tuple(layer for layer, kind, *_ in SURFACE_LAYERS if kind != "water")


def _clip(faces, base, normal):
    """Clip 3-D tire triangles to the vertical prism above a ground triangle.

    Store (x, y, signed gap) even for vertical sidewalls. The gap above the
    plane is affine, hence its minimum is attained at a clipped ring vertex.
    """
    points = faces.reshape(-1, 3).copy()
    # Interpolate the gap directly so exact contact stays zero across a cut.
    points[:, 2] = (points - base[0]) @ normal / normal[2]
    ring = np.repeat(np.arange(len(faces)), 3)
    for a, b in zip(base, base[[1, 2, 0]]):
        if not len(points):
            break
        # Each ring is contiguous. Pair every vertex with its own predecessor.
        first = np.r_[0, np.flatnonzero(np.diff(ring)) + 1]
        prev = np.arange(len(points)) - 1
        prev[first] = np.r_[first[1:], len(points)] - 1
        x, y = (points[:, :2] - a[:2]).T
        side = ((b[0] - a[0]) * y - (b[1] - a[1]) * x) * np.sign(normal[2])
        inside = side >= 0
        crossing = inside[prev] != inside
        # Along each edge output its crossing (if any), then its inside endpoint.
        row, endpoint = np.nonzero(np.column_stack((crossing, inside)))
        result = points[row].copy()
        j = np.flatnonzero(endpoint == 0)
        end = row[j]
        start = prev[end]
        t = side[start] / (side[start] - side[end])
        result[j] = points[start] + t[:, None] * (points[end] - points[start])
        ring, points = ring[row], result
    return points


def clearance(tire, ground):
    """Return the minimum over all overlaps. Missing ground is never a zero gap."""
    tire = np.asarray(tire, dtype=float)
    ground = np.asarray(ground, dtype=float).reshape(-1, 3, 3)
    require(tire.ndim == 3 and tire.shape[1:] == (3, 3) and len(tire)
            and np.isfinite(tire).all() and np.isfinite(ground).all(), "invalid tire or terrain")
    normal = np.cross(ground[:, 1] - ground[:, 0], ground[:, 2] - ground[:, 0])
    # Vertical shore faces cannot supply a ground height.
    valid = normal[:, 2] != 0
    ground, normal = ground[valid], normal[valid]
    xy = tire[:, :, :2]
    lo, hi = xy.min(axis=1), xy.max(axis=1)
    minimum = None
    for tri, n in zip(ground, normal):
        low, high = tri[:, :2].min(axis=0), tri[:, :2].max(axis=0)
        points = _clip(tire[((hi >= low) & (lo <= high)).all(axis=1)], tri, n)
        if len(points):
            distances = points[:, 2]
            require(np.isfinite(distances).all(), "invalid tire clearance")
            value = float(distances.min())
            minimum = value if minimum is None else min(value, minimum)
    coverage = "none"
    if minimum is not None:
        # The union catches holes between the support vertices and avoids double
        # counting overlapping projected triangles. Hulls handle edge-on faces.
        land = sh.union_all(sh.polygons(ground[:, :, :2]))
        sh.prepare(land)
        complete = sh.covers(land, sh.convex_hull(sh.multipoints(xy))).all()
        coverage = "full" if complete else "partial"
    return {"coverage": coverage, "min_clearance_m": minimum}


def measure(vehicles, blocks):
    """Index small wheel footprints, stream terrain blocks, keep unknown vehicles."""
    rows = {name: {} for name in sorted(vehicles)}
    keys = [(name, wheel) for name in rows for wheel in sorted(vehicles[name])]
    negative = covered = 0
    if keys:
        faces = [vehicles[name][wheel] for name, wheel in keys]
        boxes = [sh.box(*f[..., :2].min(axis=(0, 1)), *f[..., :2].max(axis=(0, 1)))
                 for f in faces]
        index = sh.STRtree(boxes)
        nearby = [[] for _ in keys]
        for block in blocks:
            if not len(block):
                continue
            xy = block[..., :2]
            bounds = sh.box(*xy.min(axis=(0, 1)), *xy.max(axis=(0, 1)))
            hits = index.query(bounds)
            if not len(hits):
                continue
            lo, hi = xy.min(axis=1), xy.max(axis=1)
            for i in hits:
                x, y, u, v = boxes[i].bounds
                take = ((hi >= (x, y)) & (lo <= (u, v))).all(axis=1)
                if take.any():
                    nearby[i].append(block[take])
        for (name, wheel), tire, pieces in zip(keys, faces, nearby):
            row = clearance(tire, np.concatenate(pieces) if pieces else [])
            rows[name][wheel] = row
            gap = row["min_clearance_m"]
            negative += int(gap is not None and gap < 0)
            covered += int(row["coverage"] == "full")
    # One body and four independent wheels is the current Outdoor asset contract.
    complete = all(len(wheels) == 4 for wheels in rows.values()) and covered == len(keys)
    status = "REVIEW" if negative else "CLEAR"
    if not complete:
        status = "UNVERIFIED"
    if not rows:
        status = "N/A"
    return dict(status=status, expected=4 * len(rows), identified=len(keys),
                fully_covered=covered, negative=negative, vehicles=rows)


def from_render(path, inventory):
    """LoD1 reopened world triangles, including reviewed vehicles, excluding candidates."""
    vehicles = {r["id"]: {} for r in inventory
                if r["cls"] == "vehicle" and r["status"] != "candidate"}
    if not vehicles:
        return measure({}, [])
    with np.load(path, allow_pickle=False) as archive:
        xyz, layers, index = archive["xyz"], archive["layer"], archive["index"]
        names = archive["id"].tolist()
        starts = np.r_[0, np.flatnonzero(np.diff(index)) + 1, len(index)]
        require(len(set(names)) == len(names) and len(starts) == len(names) + 1 and
                np.array_equal(index[starts[:-1]], np.arange(len(names))), "invalid render order")
        slices = {name: slice(a, b) for name, a, b in zip(names, starts, starts[1:])}
        for key, parts in vehicles.items():
            triangles = xyz[slices[key]]
            field = key + "_parts"
            if field not in archive:
                continue
            labels = archive[field]
            ids = np.unique(labels)
            require(labels.shape == (len(triangles),) and labels.dtype.kind in "iu"
                    and np.array_equal(ids, np.arange(len(ids))), "invalid wheel labels")
            for label in ids[1:]:
                parts[f"{key}_W{label}"] = triangles[labels == label]
        blocks = (xyz[i:i + BLOCK][np.isin(layers[i:i + BLOCK], LAND)]
                  for i in range(0, len(xyz), BLOCK))
        return measure(vehicles, blocks)
