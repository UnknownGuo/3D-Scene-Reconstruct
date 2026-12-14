#!/usr/bin/env python3
"""Stats for the local full-A ROI Poisson mesh."""
import json
import os

import numpy as np
import open3d as o3d

BASE = "/home/guo/data2/worktrees/3D-Scene-Construct_r4/runs/r4/T15_geometry_diagnosis"
MESH = os.path.join(BASE, "target_fullA_roi_poisson.ply")
PTS = os.path.join(BASE, "target_fullA_roi.ply")
OUT = os.path.join(BASE, "target_fullA_roi_poisson_stats.json")
X0, X1 = -26.1, 17.2
Y0, Y1 = 328.9, 349.2
Z0, Z1 = -108.3, -27.4
PAD = 5.0


def main():
    mesh = o3d.io.read_triangle_mesh(MESH)
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles)
    C = V[F].mean(1)
    sel = ((C[:, 0] >= X0 - PAD) & (C[:, 0] <= X1 + PAD) &
           (C[:, 1] >= Y0 - PAD) & (C[:, 1] <= Y1 + PAD) &
           (C[:, 2] >= Z0 - PAD) & (C[:, 2] <= Z1 + PAD))
    Fc = F[sel]; Cc = C[sel]
    v0, v1, v2 = V[Fc[:, 0]], V[Fc[:, 1]], V[Fc[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    ln = np.linalg.norm(cross, axis=1); ln[ln == 0] = 1
    nz = np.abs(cross[:, 2] / ln)
    comp = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V),
                                     o3d.utility.Vector3iVector(Fc))
    _, counts, _ = comp.cluster_connected_triangles()
    counts = np.asarray(counts)
    P = np.asarray(o3d.io.read_point_cloud(PTS).points)
    kd = o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)))
    idx = np.random.default_rng(0).choice(len(Cc), size=min(20000, len(Cc)), replace=False)
    d = []
    for i in idx:
        _, _, d2 = kd.search_knn_vector_3d(Cc[i], 1)
        d.append(np.sqrt(d2[0]))
    d = np.asarray(d)
    rec = {"mesh": MESH, "vertices": int(len(V)), "faces_total": int(len(F)),
           "faces_in_roi": int(len(Fc)), "area_m2": round(float(area.sum()), 1),
           "roof_faces_nz_gt_0.7": int((nz > 0.7).sum()),
           "wall_faces_nz_lt_0.3": int((nz < 0.3).sum()),
           "roof_area_m2": round(float(area[nz > 0.7].sum()), 1),
           "wall_area_m2": round(float(area[nz < 0.3].sum()), 1),
           "components": int((counts > 0).sum()),
           "largest_components": [int(x) for x in sorted(counts, reverse=True)[:8]],
           "dist_sample": int(len(d)),
           "dist_p50_p90_max_m": [round(float(np.percentile(d, q)), 2) for q in (50, 90, 100)]}
    json.dump(rec, open(OUT, "w"), indent=2)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
