#!/usr/bin/env python3
"""R5-A4: source-bound distances, bands and sampling sensitivity."""
import json
import os

import numpy as np
import open3d as o3d

BASE = "/home/guo/data2/worktrees/3D-Scene-Construct_r4/runs/r4/T15_geometry_diagnosis"
OUT = "/home/guo/data2/worktrees/3D-Scene-Construct_r5/runs/r5/A4"
FULLA_MESH = "/home/guo/data2/colmap_dense/fullA_mesh.ply"
FULLA_PTS = os.path.join(BASE, "target_fullA_roi.ply")  # 5 m pad crop of full-A cloud
UNION_MESH = os.path.join(BASE, "roofsouth25_2048", "meshed-roofsouth25.ply")
UNION_PTS = os.path.join(BASE, "roofsouth25_2048", "fused.ply")
X0, X1, Y0, Y1, Z0, Z1 = -26.1, 17.2, 328.9, 349.2, -108.3, -27.4
PAD = 2.0


def load_ply(path):
    m = o3d.io.read_triangle_mesh(path)
    m.remove_duplicated_vertices(); m.remove_degenerate_triangles()
    return np.asarray(m.vertices), np.asarray(m.triangles)


def faces_in_pad(V, F):
    C = V[F].mean(1)
    sel = ((C[:, 0] >= X0 - PAD) & (C[:, 0] <= X1 + PAD) &
           (C[:, 1] >= Y0 - PAD) & (C[:, 1] <= Y1 + PAD) &
           (C[:, 2] >= Z0 - PAD) & (C[:, 2] <= Z1 + PAD))
    return F[sel], C[sel]


def points_in_pad(path):
    P = np.asarray(o3d.io.read_point_cloud(path).points)
    sel = ((P[:, 0] >= X0 - PAD) & (P[:, 0] <= X1 + PAD) &
           (P[:, 1] >= Y0 - PAD) & (P[:, 1] <= Y1 + PAD) &
           (P[:, 2] >= Z0 - PAD) & (P[:, 2] <= Z1 + PAD))
    return P[sel]


def kd(P):
    return o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)))


def dist(k, Q):
    out = np.empty(len(Q))
    for i, q in enumerate(Q):
        _, _, d2 = k.search_knn_vector_3d(q, 1); out[i] = np.sqrt(d2[0])
    return out


def sample_area(V, F, n=100000, seed=851):
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    a = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(F), size=n, p=a / a.sum())
    r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
    P = (1 - r1)[:, None] * v0[idx] + (r1 * (1 - r2))[:, None] * v1[idx] + (r1 * r2)[:, None] * v2[idx]
    return P


def main():
    os.makedirs(OUT, exist_ok=True)
    rec = {}
    # full-A mesh vs full-A cloud, 2 m pad
    V, F = load_ply(FULLA_MESH); Fc, Cc = faces_in_pad(V, F)
    P = points_in_pad(FULLA_PTS); k = kd(P)
    d = dist(k, Cc)
    rec["fullA_mesh_vs_fullA_cloud"] = {
        "mesh": FULLA_MESH, "cloud": FULLA_PTS, "pad_m": PAD,
        "mesh_faces": int(len(Fc)), "cloud_points": int(len(P)),
        "p50_p90_max_m": [round(float(np.percentile(d, q)), 3) for q in (50, 90, 100)],
        "faces_gt_2m": int((d > 2).sum())}
    # union mesh bands, 2 m pad
    V, F = load_ply(UNION_MESH); Fc, Cc = faces_in_pad(V, F)
    cr = np.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    ln = np.linalg.norm(cr, axis=1); ln[ln == 0] = 1
    nz = np.abs(cr[:, 2] / ln)
    horiz = nz > 0.7
    bands = {
        "near_ground_z_le_-100": (Cc[:, 2] <= -100) & horiz,
        "middle_-100_to_-32": (Cc[:, 2] > -100) & (Cc[:, 2] <= -32) & horiz,
        "top_z_gt_-32": (Cc[:, 2] > -32) & horiz,
    }
    rec["union_bands"] = {k2: {"faces": int(v.sum()), "area_m2": round(float(area[v].sum()), 2)}
                          for k2, v in bands.items()}
    rec["union_bands"]["horizontal_total"] = round(float(area[horiz].sum()), 2)
    P2 = points_in_pad(UNION_PTS); k2 = kd(P2)
    dface = dist(k2, Cc)
    S = sample_area(V, Fc, 100000, 851); ds = dist(k2, S)
    rec["union_distances"] = {
        "cloud": UNION_PTS, "cloud_points": int(len(P2)),
        "face_uniform_p50_p90_max_m": [round(float(np.percentile(dface, q)), 3) for q in (50, 90, 100)],
        "area_uniform_p50_p90_max_m": [round(float(np.percentile(ds, q)), 3) for q in (50, 90, 100)],
        "area_sample_n": 100000, "seed": 851, "direction": "mesh->cloud"}
    # full-A ROI Poisson main component (recompute)
    V, F = load_ply(os.path.join(BASE, "target_fullA_roi_poisson.ply"))
    m2 = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    _, counts, _ = m2.cluster_connected_triangles(); counts = np.asarray(counts)
    rec["fullA_poisson_components"] = {"components": int((counts > 0).sum()),
                                       "main_faces": int(counts.max()),
                                       "total_faces": int(len(F)),
                                       "main_fraction": round(float(counts.max() / len(F)), 4)}
    json.dump(rec, open(os.path.join(OUT, "metrics.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(rec, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
