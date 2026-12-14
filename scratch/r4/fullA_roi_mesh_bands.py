#!/usr/bin/env python3
"""Z-banded area stats for the full-A ROI Poisson mesh."""
import json
import os

import numpy as np
import open3d as o3d

BASE = "/home/guo/data2/worktrees/3D-Scene-Construct_r4/runs/r4/T15_geometry_diagnosis"
MESH = os.path.join(BASE, "target_fullA_roi_poisson.ply")
OUT = os.path.join(BASE, "target_fullA_roi_poisson_bands.json")


def main():
    m = o3d.io.read_triangle_mesh(MESH)
    V = np.asarray(m.vertices); F = np.asarray(m.triangles)
    C = V[F].mean(1)
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    a = 0.5 * np.linalg.norm(cr, axis=1)
    ln = np.linalg.norm(cr, axis=1); ln[ln == 0] = 1
    nz = np.abs(cr[:, 2] / ln)
    bands = {
        "roof_top_z_gt_-32": (C[:, 2] > -32) & (nz > 0.7),
        "roof_top_any": (C[:, 2] > -32),
        "wall_z_-100_-35": (C[:, 2] > -100) & (C[:, 2] < -35) & (nz < 0.3),
        "ground_z_le_-100": C[:, 2] <= -100,
        "mid": (C[:, 2] >= -100) & (C[:, 2] <= -32),
    }
    rec = {k: {"faces": int(v.sum()), "area_m2": round(float(a[v].sum()), 1)}
           for k, v in bands.items()}
    rec["bbox"] = [round(float(x), 2) for x in
                   [V[:, 0].min(), V[:, 1].min(), V[:, 2].min(),
                    V[:, 0].max(), V[:, 1].max(), V[:, 2].max()]]
    json.dump(rec, open(OUT, "w"), indent=2)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
