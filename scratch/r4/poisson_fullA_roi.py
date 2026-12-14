#!/usr/bin/env python3
"""Local Poisson on the full-A target ROI cloud (allowed local mesh experiment)."""
import os

import numpy as np
import open3d as o3d

BASE = "/home/guo/data2/worktrees/3D-Scene-Construct_r4/runs/r4/T15_geometry_diagnosis"
SRC = os.path.join(BASE, "target_fullA_roi.ply")
OUT = os.path.join(BASE, "target_fullA_roi_poisson.ply")
STATS = os.path.join(BASE, "target_fullA_roi_poisson_stats.json")


def main():
    pcd = o3d.io.read_point_cloud(SRC)
    print("points", len(pcd.points), "normals", pcd.has_normals())
    if not pcd.has_normals():
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=30))
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=10, width=0, scale=1.1, linear_fit=False, n_threads=16)
    print("raw", len(mesh.vertices), len(mesh.triangles))
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    o3d.io.write_triangle_mesh(OUT, mesh, write_ascii=False)
    print("wrote", OUT, len(mesh.vertices), len(mesh.triangles))


if __name__ == "__main__":
    main()
