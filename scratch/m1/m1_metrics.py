#!/usr/bin/env python3
"""M1 quantitative acceptance for the L1 mesh (run on the load_mesh-passing
candidate).  Metrics per roadmap M1 stop-line: main bodies closed, no whole
missing facade, no large curtains/debris.  Read-only on inputs."""
import json
import os
import sys

import numpy as np

REPO = "/home/guo/data2/worktrees/3D-Scene-Construct_r4"
sys.path.insert(0, os.path.join(REPO, "pipeline"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mesh_io  # noqa: E402

M1 = "/home/guo/data2/colmap_dense/m1"
MESH = os.path.join(M1, "meshed-poisson-d10t10_face_exclusion_candidate.ply")
L1 = json.load(open(os.path.join(M1, "L1_region.json"), encoding="utf-8"))["L1"]
OUT = os.path.join(M1, "validate", "M1_metrics.json")

CELL = 2.5
X0, Y0 = -340.0, -15.0


def main():
    m = mesh_io.load_mesh(MESH)
    V = np.asarray(m["vertices"], np.float64)
    F = np.asarray(m["faces"], np.int64)
    tri = V[F]
    cen = tri.mean(axis=1)
    # ground: median z of face centroids whose centroid-z is in the bulk low band
    low = cen[cen[:, 2] < -95.0][:, 2]
    ground = float(np.median(low))
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    edge = np.stack([
        np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
        np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
        np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)], axis=1)

    # per-cell zmax over the analysis grid (reuse l1_select convention)
    okv = (cen[:, 0] >= X0) & (cen[:, 1] >= Y0)
    nx, ny = 260, 220
    ix = np.clip(((cen[okv, 0] - X0) / CELL).astype(int), 0, nx - 1)
    iy = np.clip(((cen[okv, 1] - Y0) / CELL).astype(int), 0, ny - 1)
    zmax = np.full((ny, nx), -np.inf)
    np.maximum.at(zmax, (iy, ix), cen[okv, 2])
    tall = zmax > ground + 12.0

    # blobs via union-find on the tall mask (same as l1_select)
    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    labels = np.zeros_like(tall, dtype=np.int64)
    nxt = 0
    for iy_ in range(ny):
        row = tall[iy_]
        up = labels[iy_ - 1] if iy_ > 0 else None
        for ix_ in np.flatnonzero(row):
            u = int(up[ix_]) if up is not None else 0
            l = int(labels[iy_, ix_ - 1]) if ix_ > 0 else 0
            cand = [x for x in (u, l) if x]
            if not cand:
                nxt += 1
                parent[nxt] = nxt
                labels[iy_, ix_] = nxt
            else:
                roots = [find(x) for x in cand]
                mm = min(roots)
                labels[iy_, ix_] = mm
                for r in roots:
                    parent[r] = mm

    # per-L1-building footprint = tall-blob cells whose center is nearest to
    # the L1 building centers recorded by l1_select
    # per-L1-building: high cells (roof band, above any tree bridge) assigned to
    # the nearest recorded building center (Voronoi over the three centers).
    centers = [(b["cx"], b["cy"]) for b in L1["buildings"]]
    high = tall & (zmax > ground + 20.0)
    hys, hxs = np.where(high)
    hcx = hxs * CELL + X0 + 1.25
    hcy = hys * CELL + Y0 + 1.25
    rep = {}
    for bi, (cx, cy) in enumerate(centers):
        d_all = np.stack([np.hypot(hcx - a, hcy - b) for a, b in centers])
        nearest = d_all.argmin(axis=0)
        sel = (nearest == bi) & (d_all.min(axis=0) <= 55.0)
        n = int(sel.sum())
        if n < 8:
            rep[f"b{cx}_{cy}"] = {"error": f"too few high cells near center: {n}"}
            continue
        ys_c, xs_c = hys[sel], hxs[sel]
        x0b = X0 + xs_c.min() * CELL
        x1b = X0 + (xs_c.max() + 1) * CELL
        y0b = Y0 + ys_c.min() * CELL
        y1b = Y0 + (ys_c.max() + 1) * CELL
        htop = float(zmax[ys_c, xs_c].max() - ground)
        # roof coverage: assigned high cells within 5 m of the building top
        roof_ok = float(np.mean(zmax[ys_c, xs_c] > zmax[ys_c, xs_c].max() - 5.0))
        # facades: faces near each of the 4 bbox sides in the vertical band
        side = {}
        for k, (sel, val, fix) in {
            "N": (cen[:, 1] > y0b - 2.0, cen[:, 1], y0b),
            "S": (cen[:, 1] < y1b + 2.0, -cen[:, 1], -y1b),
            "W": (cen[:, 0] < x0b + 2.0, cen[:, 0], x0b),
            "E": (cen[:, 0] > x1b - 2.0, -cen[:, 0], -x1b),
        }.items():
            msk = (sel) & (np.abs(val - fix) <= 2.0) & \
                  (cen[:, 2] > ground + 1.5) & (cen[:, 2] < ground + max(htop - 1.5, 2.0)) & \
                  (cen[:, 0] >= x0b - 3) & (cen[:, 0] <= x1b + 3) & \
                  (cen[:, 1] >= y0b - 3) & (cen[:, 1] <= y1b + 3)
            side[k] = {"faces": int(msk.sum()), "area_m2": round(float(area[msk].sum()), 1)}
        rep[f"b{cx}_{cy}"] = {
            "center": [cx, cy], "cells": n, "footprint_m2": round(n * CELL * CELL, 1),
            "bbox": [round(x0b, 1), round(x1b, 1), round(y0b, 1), round(y1b, 1)],
            "height_m": round(htop, 1), "roof_top5m_coverage": round(roof_ok, 3),
            "facade": side,
        }

    # curtains / debris: faces high above ground and outside every tall blob
    gx = np.clip(((cen[:, 0] - X0) / CELL).astype(int), 0, nx - 1)
    gy = np.clip(((cen[:, 1] - Y0) / CELL).astype(int), 0, ny - 1)
    in_any = tall[gy, gx]
    curtain = (cen[:, 2] > ground + 35.0) & (~in_any)
    bigface = edge.max(axis=1) > 12.0
    debris = {
        "faces_above_35m_outside_tall_cells": int(curtain.sum()),
        "area_above_35m_outside_m2": round(float(area[curtain].sum()), 1),
        "faces_with_edge_gt_12m": int(bigface.sum()),
        "area_edge_gt_12m_m2": round(float(area[bigface].sum()), 1),
        "max_edge_m": round(float(edge.max()), 2),
    }

    out = {"mesh": MESH, "ground_m": round(ground, 1), "buildings": rep, "debris": debris}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
