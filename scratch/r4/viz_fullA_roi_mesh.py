#!/usr/bin/env python3
"""Visualize the local full-A ROI Poisson mesh."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

BASE = "/home/guo/data2/worktrees/3D-Scene-Construct_r4/runs/r4/T15_geometry_diagnosis"
MESH = os.path.join(BASE, "target_fullA_roi_poisson.ply")
OUT = os.path.join(BASE, "fullA_roi_mesh_viz.png")
X0, X1 = -26.1, 17.2
Y0, Y1 = 328.9, 349.2


def main():
    m = o3d.io.read_triangle_mesh(MESH)
    V = np.asarray(m.vertices); F = np.asarray(m.triangles)
    C = V[F].mean(1)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(C), size=min(250000, len(C)), replace=False)
    C = C[idx]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    ax = axes[0]
    ax.scatter(C[:, 0], C[:, 1], s=0.3, c=np.clip(C[:, 2], -115, -24),
               cmap="viridis", alpha=0.5)
    ax.add_patch(plt.Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fill=False, ec="r", lw=1.2))
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_title("full-A ROI Poisson: top view (color=z)")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax = axes[1]
    ax.scatter(C[:, 0], C[:, 2], s=0.3, c="tab:blue", alpha=0.35, label="x-z")
    ax.scatter(C[:, 1], C[:, 2], s=0.3, c="tab:red", alpha=0.35, label="y-z")
    ax.axhline(-27.4, color="k", ls="--", lw=1)
    ax.axhline(-108.3, color="gray", ls=":", lw=1)
    ax.set_xlabel("x or y"); ax.set_ylabel("z"); ax.grid(alpha=0.3)
    ax.set_title("full-A ROI Poisson: height"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT, dpi=150)
    print(OUT)


if __name__ == "__main__":
    main()
