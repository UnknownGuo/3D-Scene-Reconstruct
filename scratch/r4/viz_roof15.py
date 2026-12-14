#!/usr/bin/env python3
"""Visualize the roof15 2048 result inside the id18 ROI."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from c3c4_geometry import X0, X1, Y0, Y1, Z0, Z1  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "runs", "r4", "T15_geometry_diagnosis")
FUSED = os.path.join(REPO, "runs", "r4", "T15_geometry_diagnosis",
                     "roof15_2048", "fused.ply")
MESH = os.path.join(REPO, "runs", "r4", "T15_geometry_diagnosis",
                    "roof15_2048", "meshed-roof15.ply")


def main():
    P = np.asarray(o3d.io.read_point_cloud(FUSED).points)
    sel = ((P[:, 0] >= X0 - 2) & (P[:, 0] <= X1 + 2) & (P[:, 1] >= Y0 - 2) &
           (P[:, 1] <= Y1 + 2) & (P[:, 2] >= Z0 - 2) & (P[:, 2] <= Z1 + 2))
    P = P[sel]
    mesh = o3d.io.read_triangle_mesh(MESH)
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles)
    C = V[F].mean(1)
    sel = ((C[:, 0] >= X0) & (C[:, 0] <= X1) & (C[:, 1] >= Y0) & (C[:, 1] <= Y1) &
           (C[:, 2] >= Z0) & (C[:, 2] <= Z1))
    Cc = C[sel]

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    ax = axes[0]
    ax.scatter(P[:, 0], P[:, 1], s=1, c=np.clip(P[:, 2], -110, -25),
               cmap="viridis", alpha=0.5, label=f"fused ({len(P)})")
    ax.scatter(Cc[:, 0], Cc[:, 1], s=2, c="tab:orange", alpha=0.25,
               label=f"mesh faces ({len(Cc)})")
    ax.add_patch(plt.Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fill=False, ec="k", lw=1.2))
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    ax.set_title("roof15 2048: top view (color=z)")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")

    ax = axes[1]
    ax.scatter(P[:, 0], P[:, 2], s=1, c="tab:blue", alpha=0.4, label="fused")
    ax.scatter(P[:, 1], P[:, 2], s=1, c="tab:red", alpha=0.4, label="fused (y-z)")
    ax.axhline(Z1, color="k", ls="--", lw=1)
    ax.axhline(Z0, color="gray", ls=":", lw=1)
    ax.set_xlabel("x or y (m)"); ax.set_ylabel("z (m)")
    ax.set_title("roof15 2048: height profile")
    ax.grid(alpha=0.3); ax.legend(fontsize=7)

    fig.tight_layout()
    p = os.path.join(OUT, "id18_roof15_viz.png")
    fig.savefig(p, dpi=150)
    print(p)


if __name__ == "__main__":
    main()
