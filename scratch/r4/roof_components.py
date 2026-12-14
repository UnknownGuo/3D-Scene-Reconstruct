#!/usr/bin/env python3
"""Roof-footprint components from a mesh height map (above local ground)."""
import argparse
import json
import os

import cv2
import numpy as np
import open3d as o3d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell", type=float, default=0.5)
    ap.add_argument("--height", type=float, default=5.0)
    ap.add_argument("--transform", default="")
    ap.add_argument("--playground", default="-25.8,366.2")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    m = o3d.io.read_triangle_mesh(a.mesh)
    m.remove_duplicated_vertices(); m.remove_degenerate_triangles()
    V = np.asarray(m.vertices, np.float64); F = np.asarray(m.triangles, np.int64)
    if a.transform:
        M = np.asarray(json.load(open(a.transform))["meshes"]["A"]["transform"]["matrix"])
        V = (np.c_[V, np.ones(len(V))] @ M.T)[:, :3]
    x0, y0 = V[:, 0].min() - 5, V[:, 1].min() - 5
    x1, y1 = V[:, 0].max() + 5, V[:, 1].max() + 5
    nx = int(np.ceil((x1 - x0) / a.cell)); ny = int(np.ceil((y1 - y0) / a.cell))
    xs = x0 + (np.arange(nx) + 0.5) * a.cell; ys = y0 + (np.arange(ny) + 0.5) * a.cell
    xx, yy = np.meshgrid(xs, ys)
    zstart = float(V[:, 2].max()) + 50
    rays = np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, zstart),
                     np.zeros(xx.size), np.zeros(xx.size), np.full(xx.size, -1.0)], axis=1)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32))))
    t = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy().reshape(ny, nx)
    z = np.where(np.isfinite(t), zstart - t, np.nan)
    ground = float(np.nanpercentile(z, 2))
    mask = (z > ground + a.height).astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = []
    for k in range(1, n):
        area = stats[k, cv2.CC_STAT_AREA] * a.cell * a.cell
        if area < 40:
            continue
        x, y, w, h = stats[k, cv2.CC_STAT_LEFT], stats[k, cv2.CC_STAT_TOP], \
            stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
        cx, cy = cents[k]
        zz = z[lab == k]
        comps.append({
            "id": int(k), "area_m2": round(float(area), 1),
            "bbox": [round(x0 + x * a.cell, 1), round(y0 + y * a.cell, 1),
                     round(x0 + (x + w) * a.cell, 1), round(y0 + (y + h) * a.cell, 1)],
            "centroid": [round(x0 + cx * a.cell, 1), round(y0 + cy * a.cell, 1)],
            "aspect": round(float(max(w, h) / max(1, min(w, h))), 2),
            "z_mean": round(float(np.nanmean(zz)), 1),
            "z_max": round(float(np.nanmax(zz)), 1),
        })
    comps.sort(key=lambda c: -c["area_m2"])
    px, py = [float(v) for v in a.playground.split(",")]
    for c in comps:
        bx = c["bbox"]
        dx = max(bx[0] - px, 0, px - bx[2]); dy = max(bx[1] - py, 0, py - bx[3])
        c["dist_to_playground_m"] = round(float(np.hypot(dx, dy)), 1)
    img = cv2.cvtColor(np.where(mask > 0, 230, 40).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for rank, c in enumerate(comps[:12], start=1):
        k = c["id"]
        col = (0, 0, 255) if c["dist_to_playground_m"] < 25 else (0, 200, 0)
        img[lab == k] = col
        u = int((c["centroid"][0] - x0) / a.cell); v = int((c["centroid"][1] - y0) / a.cell)
        cv2.putText(img, str(rank), (u - 4, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 2)
        cv2.putText(img, str(rank), (u - 4, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1)
    pu = int((px - x0) / a.cell); pv = int((py - y0) / a.cell)
    cv2.drawMarker(img, (pu, pv), (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.imwrite(a.out, img)
    json.dump({"mesh": a.mesh, "ground_z": ground, "height_threshold_m": a.height,
               "playground_xy": [px, py], "components": comps[:30], "out": a.out},
              open(os.path.splitext(a.out)[0] + ".json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(comps[:15], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
