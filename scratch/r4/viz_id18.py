#!/usr/bin/env python3
"""Human-review visualizations for the id18 ROI."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "runs", "r4", "T15_geometry_diagnosis")
X0, X1 = -26.1, 17.2
Y0, Y1 = 328.9, 349.2
Z0, Z1 = -108.3, -27.4
PLAY = (-25.8, 366.2)


def crop(path):
    P = np.asarray(o3d.io.read_point_cloud(path).points)
    sel = ((P[:, 0] >= X0 - 3) & (P[:, 0] <= X1 + 3) & (P[:, 1] >= Y0 - 3) &
           (P[:, 1] <= Y1 + 3) & (P[:, 2] >= Z0 - 3) & (P[:, 2] <= Z1 + 3))
    return P[sel]


def main():
    os.makedirs(OUT, exist_ok=True)
    t50 = crop("/home/guo/data2/colmap_dense/target50_2048/fused.ply")
    c80 = crop("/home/guo/data2/colmap_dense/colmap80_2048/fused.ply")
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(c80[:, 0], c80[:, 1], s=1, c="tab:blue", alpha=0.35,
               label=f"colmap80 fused ({len(c80)})")
    ax.scatter(t50[:, 0], t50[:, 1], s=2, c="tab:red", alpha=0.6,
               label=f"target50 fused ({len(t50)})")
    ax.add_patch(plt.Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fill=False,
                               ec="k", lw=1.5, label="id18 ROI"))
    ax.plot(*PLAY, "g+", ms=14, label="playground (old target XY)")
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel("local x (m)"); ax.set_ylabel("local y (m)")
    ax.set_title("id18 ROI: fused points (top view)")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout(); p = os.path.join(OUT, "id18_points_top.png")
    fig.savefig(p, dpi=150); print(p)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (a, b, lab) in zip(axes, [(0, 2, "x-z"), (1, 2, "y-z")]):
        ax.scatter(c80[:, a], c80[:, b], s=1, c="tab:blue", alpha=0.35, label="colmap80")
        ax.scatter(t50[:, a], t50[:, b], s=2, c="tab:red", alpha=0.6, label="target50")
        ax.axhline(Z1, color="k", ls="--", lw=1, label="roof plane (mesh z max)")
        ax.axhline(Z0, color="gray", ls=":", lw=1, label="ground")
        ax.set_xlabel("x (m)" if a == 0 else "y (m)"); ax.set_ylabel("z (m)")
        ax.set_title(f"id18 fused points ({lab})"); ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout(); p = os.path.join(OUT, "id18_points_side.png")
    fig.savefig(p, dpi=150); print(p)

    mesh = o3d.io.read_triangle_mesh("/home/guo/data2/colmap_dense/fullA_mesh.ply")
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles)
    C = V[F].mean(1)
    sel = ((C[:, 0] >= X0) & (C[:, 0] <= X1) & (C[:, 1] >= Y0) & (C[:, 1] <= Y1) &
           (C[:, 2] >= Z0) & (C[:, 2] <= Z1))
    Cc = C[sel]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(c80[:, 0], c80[:, 1], s=1, c="tab:blue", alpha=0.25, label="colmap80 fused")
    ax.scatter(Cc[:, 0], Cc[:, 1], s=3, c="tab:orange", alpha=0.6,
               label=f"fullA mesh faces ({len(Cc)})")
    ax.add_patch(plt.Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fill=False, ec="k", lw=1.5))
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_title("id18 ROI: fullA mesh vs colmap80 fused")
    ax.legend(fontsize=7)
    fig.tight_layout(); p = os.path.join(OUT, "id18_mesh_vs_points.png")
    fig.savefig(p, dpi=150); print(p)


if __name__ == "__main__":
    main()
