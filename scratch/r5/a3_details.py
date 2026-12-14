#!/usr/bin/env python3
"""R5-A3 details: degenerate faces, non-manifold edge locations, local plots."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import mesh_io  # noqa: E402

BASE = "/home/guo/data2/worktrees/3D-Scene-Construct_r4/runs/r4/T15_geometry_diagnosis"
OUT = os.path.join(REPO, "runs", "r5", "A3")
TARGET = os.path.join(BASE, "target_fullA_roi_poisson.ply")
ROOF15 = os.path.join(BASE, "roof15_2048", "meshed-roof15.ply")
ROOF25 = os.path.join(BASE, "roofsouth25_2048", "meshed-roofsouth25.ply")


def raw(path):
    with open(path, "rb") as f:
        fmt, elems = mesh_io._header(f)
        endian = "<" if fmt == "binary_little_endian" else ">"
        return mesh_io._read_binary(f, elems, endian)


def edges(F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0)
    e.sort(1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    return uniq, counts


def plot_bad(V, bad_faces, center, path, title):
    if len(bad_faces) == 0:
        return
    Fb = bad_faces
    pts = V[np.unique(Fb.ravel())]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(V[:, 0], V[:, 2], s=0.05, c="lightgray", alpha=0.3)
    ax.scatter(pts[:, 0], pts[:, 2], s=20, c="red", label="bad vertices")
    ax.set_xlim(center[0] - 15, center[0] + 15)
    ax.set_ylim(center[2] - 15, center[2] + 15)
    ax.set_xlabel("x"); ax.set_ylabel("z"); ax.grid(alpha=0.3)
    ax.set_title(title); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    rec = {}
    for key, path, center in (("roof15", ROOF15, [2.53, 348.32, -60.35]),
                              ("roofsouth25", ROOF25, [-52.14, 260.55, -83.65])):
        V, F, _, _ = raw(path)
        bad = np.where(~np.isfinite(V).all(1))[0]
        badf = np.where(~np.isfinite(V[F]).all(axis=(1, 2)))[0] if len(bad) else np.array([], int)
        rec[key] = {"nonfinite_vertices": int(len(bad)),
                    "faces_with_nonfinite": int(len(badf)),
                    "bad_vertices": [[int(i), *[float(x) if np.isfinite(x) else None for x in V[i]]] for i in bad],
                    "adjacent_finite_mean": [round(float(x), 2) for x in
                                             V[np.unique(F[badf].ravel())[np.isfinite(
                                                 V[np.unique(F[badf].ravel())]).all(1)]].mean(0)]
                    if len(badf) else None}
        plot_bad(V, F[badf] if len(badf) else np.zeros((0, 3), int), center,
                 os.path.join(OUT, f"{key}_bad_region.png"),
                 f"{key}: red = bad vertices/faces")
    V, F, _, _ = raw(TARGET)
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    deg = np.where(area <= 1e-12)[0]
    u, c = edges(F)
    nm = u[c > 2]
    mids = V[nm].mean(1)
    x0, x1, y0, y1, z0, z1 = -26.1, 17.2, 328.9, 349.2, -108.3, -24.0
    inside = ((mids[:, 0] >= x0 - 5) & (mids[:, 0] <= x1 + 5) &
              (mids[:, 1] >= y0 - 5) & (mids[:, 1] <= y1 + 5) &
              (mids[:, 2] >= z0 - 5) & (mids[:, 2] <= z1 + 5))
    rec["target_fullA_roi"] = {
        "degenerate_faces": int(len(deg)),
        "degenerate_indices": deg[:50].tolist(),
        "degenerate_areas": [float(area[i]) for i in deg[:20]],
        "non_manifold_edges": int(len(nm)),
        "non_manifold_inside_5m_pad": int(inside.sum()),
        "non_manifold_outside_5m_pad": int((~inside).sum()),
        "non_manifold_midpoints_first20": mids[:20].round(2).tolist(),
    }
    json.dump(rec, open(os.path.join(OUT, "mesh_details_strict.json"), "w"), ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(rec, ensure_ascii=False, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
