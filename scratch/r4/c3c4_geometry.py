#!/usr/bin/env python3
"""C3/C4: fused-point density and mesh quality inside the id18 ROI."""
import json
import os
import sys

import numpy as np
import open3d as o3d

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "runs", "r4", "T15_geometry_diagnosis")
X0, X1 = -26.1, 17.2
Y0, Y1 = 328.9, 349.2
Z0, Z1 = -108.3, -27.4
PAD = 2.0

FUSED = {
    "target50": "/home/guo/data2/colmap_dense/target50_2048/fused.ply",
    "colmap80": "/home/guo/data2/colmap_dense/colmap80_2048/fused.ply",
}
MESHES = {
    "fullA_mesh": "/home/guo/data2/colmap_dense/fullA_mesh.ply",
    "target50_poisson": "/home/guo/data2/colmap_dense/target50_2048/meshed-poisson.ply",
}


def crop_points(path):
    pc = o3d.io.read_point_cloud(path)
    P = np.asarray(pc.points)
    sel = ((P[:, 0] >= X0 - PAD) & (P[:, 0] <= X1 + PAD) &
           (P[:, 1] >= Y0 - PAD) & (P[:, 1] <= Y1 + PAD) &
           (P[:, 2] >= Z0 - PAD) & (P[:, 2] <= Z1 + PAD))
    return P[sel]


def point_stats(P):
    if len(P) == 0:
        return {"points": 0}
    z = P[:, 2]
    surfaces = {
        "roof_band": float(((z > Z1 - 3) & (z < Z1 + 3)).sum()),
        "south_band": float(((np.abs(P[:, 1] - Y0) < 1.5)).sum()),
        "north_band": float(((np.abs(P[:, 1] - Y1) < 1.5)).sum()),
        "west_band": float(((np.abs(P[:, 0] - X0) < 1.5)).sum()),
        "east_band": float(((np.abs(P[:, 0] - X1) < 1.5)).sum()),
        "ground_le_-100": int((z <= -100).sum()),
        "building_z_gt_-100": int((z > -100).sum()),
    }
    # Bin density by 10 m height slices.
    hist = {}
    for a in range(-110, -20, 10):
        hist[f"{a}..{a+10}"] = int(((z >= a) & (z < a + 10)).sum())
    return {"points": int(len(P)), "z_p1_p50_p99": [round(float(v), 1) for v in
                                                    np.percentile(z, [1, 50, 99])],
            "xy_bbox": [round(float(v), 1) for v in
                        [P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()]],
            "surface_bands": surfaces, "z_hist_10m": hist}


def mesh_stats(path, fused_pts):
    mesh = o3d.io.read_triangle_mesh(path)
    mesh.remove_duplicated_vertices(); mesh.remove_degenerate_triangles()
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles)
    if len(F) == 0:
        return {"faces": 0}
    C = V[F].mean(1)
    sel = ((C[:, 0] >= X0 - PAD) & (C[:, 0] <= X1 + PAD) &
           (C[:, 1] >= Y0 - PAD) & (C[:, 1] <= Y1 + PAD) &
           (C[:, 2] >= Z0 - PAD) & (C[:, 2] <= Z1 + PAD))
    Fc = F[sel]; Cc = C[sel]
    if len(Fc) == 0:
        return {"faces": 0}
    v0, v1, v2 = V[Fc[:, 0]], V[Fc[:, 1]], V[Fc[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    fn = np.cross(v1 - v0, v2 - v0); ln = np.linalg.norm(fn, axis=1); ln[ln == 0] = 1
    nz = np.abs(fn[:, 2] / ln)
    comp = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V),
                                     o3d.utility.Vector3iVector(Fc))
    _, counts, _ = comp.cluster_connected_triangles()
    counts = np.asarray(counts)
    dists = np.full(len(Cc), np.nan)
    if len(fused_pts):
        kd = o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(fused_pts)))
        for i, c in enumerate(Cc):
            _, _, d2 = kd.search_knn_vector_3d(c, 1)
            dists[i] = np.sqrt(d2[0])
    return {
        "faces_in_roi": int(len(Fc)), "area_m2": round(float(area.sum()), 1),
        "roof_faces_nz_gt_0.7": int((nz > 0.7).sum()),
        "wall_faces_nz_lt_0.3": int((nz < 0.3).sum()),
        "roof_area_m2": round(float(area[nz > 0.7].sum()), 1),
        "wall_area_m2": round(float(area[nz < 0.3].sum()), 1),
        "components": int((counts > 0).sum()),
        "largest_components": [int(x) for x in sorted(counts, reverse=True)[:5]],
        "faces_gt_2m_from_fused": int((dists > 2).sum()) if np.isfinite(dists).any() else None,
        "fused_dist_p50_p90_max_m": [round(float(np.nanpercentile(dists, q)), 2)
                                     if np.isfinite(dists).any() else None
                                     for q in (50, 90, 100)],
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    rec = {"bbox": [X0, Y0, Z0, X1, Y1, Z1], "fused": {}, "mesh": {}}
    fused_sets = {}
    for k, p in FUSED.items():
        P = crop_points(p)
        fused_sets[k] = P
        rec["fused"][k] = {"path": p, **point_stats(P)}
    for k, p in MESHES.items():
        rec["mesh"][k] = {"path": p, **mesh_stats(p, fused_sets["target50"])}
    json.dump(rec, open(os.path.join(OUT, "C3C4_geometry_id18.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(rec, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
