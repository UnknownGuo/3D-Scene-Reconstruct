"""Depth-ray regression as in rayproof.py, including corroborated false blocks."""

from collections import Counter
from itertools import product

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..candidates.topology import need, normal
from .domains import spread
from .sight import bbox, proj


def screen(q, entry, cam, shape):
    from view import raster

    # proj indexes pixel centers from zero. Outdoor raster samples at (i+.5,j+.5).
    uv, z = proj(q["v"], cam)
    chip = (uv - entry["box"][:2]) / entry["stride"] + 0.5
    depth, face, _ = raster(np.c_[chip, z][q["f"]], shape[1], shape[0])
    return depth, face


def reference(c, objs):
    others = list(objs)
    need(all(o["oid"] != c["q"]["oid"] for o in others), "building in own occluder list")
    idx = np.array(list(product([0, 1], repeat=3)))
    boxes = np.array([bbox(o)[idx, np.arange(3)] for o in others]).reshape(-1, 3)
    rows = []
    for j, e in enumerate(c["pick"]):
        cam = c["cams"][e["i"]]
        D = c["data"].pop(f"z{j:d}").astype("f8")
        h, w = D.shape
        A, ai = screen(c["q"], e, cam, D.shape)
        x, y, r, s = e["box"]
        Q = np.full((h, w), np.inf, "f4")
        if len(others):
            xy, z = proj(boxes, cam)
            uv = xy.reshape(-1, len(idx), 2)
            lo = uv.min(1)
            hi = uv.max(1)
            active = (
                (hi[:, 0] >= x)
                & (hi[:, 1] >= y)
                & (lo[:, 0] <= r)
                & (lo[:, 1] <= s)
                & (z.reshape(-1, len(idx)).max(1) > 1.0)
            )
            for oidx in np.flatnonzero(active):
                b, _fi = screen(others[oidx], e, cam, D.shape)
                np.minimum(Q, b, out=Q)
        rows.append((e, cam, D, A, Q, ai))
    c["reference"] = rows


def unproject(x, y, z, e, cam):
    u = e["box"][0] + x * e["stride"] + 0.5
    v = e["box"][1] + y * e["stride"] + 0.5
    ray = (np.column_stack([u, v, np.ones(len(x))]) @ np.linalg.inv(cam["K"]).T) @ cam["R"]
    return np.array(cam["C"]) + z[:, None] * ray, ray


def other_support(c, points, origin):
    # Independent angular consistency of the observed rear hit (not of the proposed front wall).
    ok = np.zeros(len(points), "u1")
    angles = spread(c["pick"])
    for j, (e, cam, D, A, Q, _) in enumerate(c["reference"]):
        mask = (origin != j) & angles[origin, j]
        ii = np.flatnonzero(mask)
        if not len(ii):
            continue
        uv, z = proj(points[ii], cam)
        x, y = np.rint((uv - e["box"][:2]) / e["stride"]).astype("i").T
        good = (x >= 0) & (y >= 0) & (z > 1) & (x < D.shape[1]) & (y < D.shape[0])
        yy, xx = y[good], x[good]
        ok[ii[good]] += abs(D[yy, xx] - z[good]) < 0.35
    return ok


def patches(records, c):
    empty = {
        "candidate_rays": 0,
        "confirmed_far_rays": 0,
        "n_3view_cells": 0,
        "max_cells": 0,
        "max_rays": 0,
        "serious": 0,
        "examples": [],
    }
    if not records:
        return empty
    xyz, back, views, inc, dist, kind = map(np.concatenate, zip(*records))
    empty["candidate_rays"] = len(xyz)
    m = (inc > 0.18) & (other_support(c, back, views) >= 1)
    empty["confirmed_far_rays"] = int(m.sum())
    if not m.any():
        return empty
    p = xyz[m]
    g = views[m]
    d = dist[m]
    role = kind[m]
    # A connected volume of spatially corroborated cells; sparse evidence is retained as tentative.
    coords, labels = np.unique(np.floor(p / 0.50).astype("i4"), axis=0, return_inverse=True)
    labels = labels.reshape(-1)
    n = len(coords)
    h = np.zeros((n, len(c["pick"])), "i4")
    np.add.at(h, (labels, g), 1)
    support = h > 0
    diverse = ((support @ spread(c["pick"])) & support).any(1)
    good = (support.sum(1) >= 3) & diverse
    cells = coords[good]
    empty["n_3view_cells"] = len(cells)
    if not len(cells):
        return empty
    tree = cKDTree(cells)
    edges = tree.sparse_distance_matrix(tree, 1.01, p=np.inf, output_type="coo_matrix")
    ncomp, z = connected_components(edges, directed=False)
    component = np.full(n, -1, "i4")
    component[good] = z
    key = component[labels]
    records = []
    for component_id in range(ncomp):
        mask = key == component_id
        N = int((z == component_id).sum())
        cnt = int(mask.sum())
        x = p[mask]
        direction = len(np.unique(g[mask]))
        severe = (N >= 3 and cnt >= 12) or (N >= 1 and cnt >= 16 and direction >= 4)
        records.append(
            {
                "cells": N,
                "rays": cnt,
                "views": direction,
                "center": x.mean(0),
                "lo": x.min(0),
                "hi": x.max(0),
                "behind_median": float(np.median(d[mask])),
                "wall_rays": int(role[mask].sum()),
                "serious": bool(severe),
            }
        )
    empty.update(
        max_cells=max(t["cells"] for t in records),
        max_rays=max(t["rays"] for t in records),
        serious=sum(t["serious"] for t in records),
        examples=sorted(records, key=lambda r: (-int(r["serious"]), -r["rays"]))[:8],
    )
    return empty


def stats(c, q):
    n = normal(q["v"], q["f"]).astype(float)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    counters = {k: Counter() for k in ("all", "primary", "review")}
    book = []
    marks = []
    for j, (e, cam, D, A, Q, ai) in enumerate(c["reference"]):
        B, bi = screen(q, e, cam, D.shape)
        valid = np.isfinite(D)
        a = valid & (A < Q)
        b = valid & (B < Q)
        old = np.minimum(Q, A)
        new = np.minimum(Q, B)
        occluded = (Q <= A) & np.isfinite(Q) & valid & (abs(Q - D) <= 0.30)
        oldfree = a & (A < D - 0.5)
        free = b & (B < D - 0.5)
        gained = free & (B < old - 0.30)
        freed = oldfree & (~free) & (new >= D - 0.5)
        oldnear = a & (abs(A - D) <= 0.30)
        near = b & (abs(B - D) <= 0.30)
        m = {
            "valid": valid,
            "old_first": a,
            "new_first": b,
            "old_free": oldfree,
            "new_free": free,
            "added_in_free": gained,
            "released": freed,
            "old_near": oldnear,
            "new_near": near,
            "old_near_lost": oldnear & ~near,
            "new_near_gained": near & ~oldnear,
            "lost_to_void": oldnear & ~np.isfinite(new),
            "correctly_removed": freed & ~b,
            "other_near": occluded,
            "other_newly_blocked": occluded & gained,
            "old_scene_hit": valid & (abs(old - D) <= 0.30),
            "new_scene_hit": valid & (abs(new - D) <= 0.30),
        }
        for tag, d in [("50", 0.50), ("80", 0.80)]:
            m["old_" + tag] = a & (abs(A - D) <= d)
            m["new_" + tag] = b & (abs(B - D) <= d)
        row = {k: int(np.count_nonzero(value)) for k, value in m.items()}
        for h in ("all", e["role"]):
            counters[h].update(row)
        book.append({"index": j, "camera": e["i"], "role": e["role"], "counts": row})
        if gained.any():
            y, x = np.where(gained)
            zz = B[y, x]
            d = D[y, x]
            X, ray = unproject(x, y, zz, e, cam)
            back = cam["C"] + d[:, None] * ray
            normals = n[bi[y, x]]
            cosine = -np.sum(normals * ray, axis=1) / np.linalg.norm(ray, axis=1)
            marks.append(
                (X, back, np.full(len(x), j, "i4"), cosine, d - zz, abs(normals[:, 2]) < 0.12)
            )
    for ctr in counters.values():
        ctr.setdefault("valid", 0)
    need(
        counters["all"]["valid"] == c["description"]["fixed_samples"]["rays"],
        "changed ray denominator",
    )
    return {"totals": counters, "views": book, "new_blocks": patches(marks, c)}
