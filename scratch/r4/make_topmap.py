#!/usr/bin/env python3
"""Top-down height map of a mesh with connected-component labels.

Read-only.  Outputs a georeferenced PNG (local metric XY) for manual building
identification; the image is an aid, not an acceptance artifact.
"""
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
    ap.add_argument("--target", default="-25.8,366.2,-71.2")
    ap.add_argument("--transform", default="")  # json file with 4x4 mesh->local
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    m = o3d.io.read_triangle_mesh(a.mesh)
    m.remove_duplicated_vertices()
    m.remove_degenerate_triangles()
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.triangles, np.int64)
    if a.transform:
        M = np.asarray(json.load(open(a.transform))["meshes"]["A"]["transform"]["matrix"])
        V = (np.c_[V, np.ones(len(V))] @ M.T)[:, :3]
    print("mesh", len(V), len(F), "bbox", V.min(0).round(1), V.max(0).round(1))
    x0, y0 = V[:, 0].min() - 5, V[:, 1].min() - 5
    x1, y1 = V[:, 0].max() + 5, V[:, 1].max() + 5
    nx = int(np.ceil((x1 - x0) / a.cell)); ny = int(np.ceil((y1 - y0) / a.cell))
    xs = x0 + (np.arange(nx) + 0.5) * a.cell
    ys = y0 + (np.arange(ny) + 0.5) * a.cell
    xx, yy = np.meshgrid(xs, ys)
    zstart = float(V[:, 2].max()) + 50.0
    rays = np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, zstart),
                     np.zeros(xx.size), np.zeros(xx.size), np.full(xx.size, -1.0)], axis=1)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32))))
    ans = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
    t = ans["t_hit"].numpy().reshape(ny, nx)
    z = np.where(np.isfinite(t), zstart - t, np.nan)
    # Hillshade from the height map.
    gy, gx = np.gradient(np.nan_to_num(z, nan=np.nanmin(z)))
    shade = 0.6 + 0.4 * np.clip(-gx - gy, -1, 1)
    zn = np.nan_to_num(z, nan=np.nanmin(z))
    znorm = (zn - np.nanmin(z)) / max(np.nanmax(z) - np.nanmin(z), 1e-6)
    lut = cv2.applyColorMap((znorm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img = (lut.astype(np.float32) * shade[..., None]).clip(0, 255).astype(np.uint8)
    img[np.isnan(z)] = (245, 245, 245)
    # Grid every 20 m and labels.
    for gx0 in np.arange(np.ceil(x0 / 20) * 20, x1, 20):
        px = int((gx0 - x0) / a.cell)
        cv2.line(img, (px, 0), (px, ny), (60, 60, 60), 1)
        cv2.putText(img, f"x{gx0:.0f}", (px + 2, 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (20, 20, 20), 1)
    for gy0 in np.arange(np.ceil(y0 / 20) * 20, y1, 20):
        py = int((gy0 - y0) / a.cell)
        cv2.line(img, (0, py), (nx, py), (60, 60, 60), 1)
        cv2.putText(img, f"y{gy0:.0f}", (2, py - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (20, 20, 20), 1)
    # Connected components (triangle clusters) annotated at their top-view centroid.
    labels, counts, _ = m.cluster_connected_triangles()
    labels = np.asarray(labels); counts = np.asarray(counts)
    order = np.argsort(counts)[::-1][:15]
    tri_c = V[F].mean(1)
    for rank, ci in enumerate(order, start=1):
        if counts[ci] < 200:
            continue
        sel = labels == ci
        c = tri_c[sel].mean(0)
        area = counts[ci] * 0.0
        px = int((c[0] - x0) / a.cell); py = int((c[1] - y0) / a.cell)
        if 0 <= px < nx and 0 <= py < ny:
            cv2.circle(img, (px, py), 9, (255, 255, 255), -1)
            cv2.circle(img, (px, py), 9, (0, 0, 0), 1)
            cv2.putText(img, str(rank), (px - 4, py + 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 0), 1)
    # Old target.
    tx, ty = [float(v) for v in a.target.split(",")[:2]]
    px = int((tx - x0) / a.cell); py = int((ty - y0) / a.cell)
    cv2.drawMarker(img, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
    cv2.putText(img, "old target", (px + 12, py - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 0, 255), 2)
    cv2.imwrite(a.out, img)
    comps = []
    for rank, ci in enumerate(order, start=1):
        if counts[ci] < 200:
            continue
        sel = labels == ci
        cc = tri_c[sel]
        comps.append({"rank": rank, "faces": int(counts[ci]),
                      "centroid_xy": [round(float(cc[:, 0].mean()), 2),
                                      round(float(cc[:, 1].mean()), 2)],
                      "bbox": [round(float(cc[:, 0].min()), 1), round(float(cc[:, 1].min()), 1),
                               round(float(cc[:, 0].max()), 1), round(float(cc[:, 1].max()), 1)],
                      "z_range": [round(float(cc[:, 2].min()), 1),
                                  round(float(cc[:, 2].max()), 1)]})
    json.dump({"mesh": a.mesh, "cell": a.cell, "bbox": [x0, y0, x1, y1],
               "components": comps, "out": a.out},
              open(os.path.splitext(a.out)[0] + ".json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(comps, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()
