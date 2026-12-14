#!/usr/bin/env python3
"""Plot non-manifold edge midpoints for the full-A ROI Poisson mesh."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import mesh_io  # noqa: E402

P = "/home/guo/data2/worktrees/3D-Scene-Construct_r4/runs/r4/T15_geometry_diagnosis/target_fullA_roi_poisson.ply"
OUT = os.path.join(REPO, "runs", "r5", "A3", "target_nonmanifold.png")


def main():
    with open(P, "rb") as f:
        fmt, elems = mesh_io._header(f)
        V, F, _, _ = mesh_io._read_binary(f, elems, "<")
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0)
    e.sort(1); u, c = np.unique(e, axis=0, return_counts=True)
    nm = u[c > 2]; mid = V[nm].mean(1)
    inside = ((mid[:, 0] >= -31.1) & (mid[:, 0] <= 22.2) &
              (mid[:, 1] >= 323.9) & (mid[:, 1] <= 354.2) &
              (mid[:, 2] >= -113.3) & (mid[:, 2] <= -19.0))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(mid[~inside, 0], mid[~inside, 1], s=8, c="tab:blue", alpha=.6, label="outside 5 m pad")
    ax.scatter(mid[inside, 0], mid[inside, 1], s=12, c="red", label="inside 5 m pad")
    ax.add_patch(plt.Rectangle((-26.1, 328.9), 43.3, 20.3, fill=False, ec="k", lw=1.2, label="id18 ROI"))
    ax.set_aspect("equal"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(f"full-A ROI Poisson: {len(nm)} non-manifold edges ({inside.sum()} inside 5 m)")
    fig.tight_layout(); fig.savefig(OUT, dpi=150)
    print(OUT)


if __name__ == "__main__":
    main()
