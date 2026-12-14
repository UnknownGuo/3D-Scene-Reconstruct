#!/usr/bin/env python3
"""Build a real L0-C input from the target50 COLMAP geometric mesh.

The mesh is in the COLMAP model frame; poses_local is an exact rigid transform
of the COLMAP camera centres (R, t fitted over all 1451 shared images).  The
manifest declares that transform instead of silently moving the mesh.
"""
import json
import os
import struct
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
sys.path.insert(0, os.path.join(REPO, "gate1"))
import colmap_io  # noqa: E402
import mesh_io  # noqa: E402
from g1_benchmark import kabsch  # noqa: E402

SRC = "/home/guo/data2/colmap_dense/target50_2048/meshed-poisson.ply"
MODEL = "/home/guo/data2/colmap_dense/colmap80_2048/sparse"
POSES = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/gate3/poses_local.json"
OUT = os.environ.get("L0C_OUT", os.path.join(REPO, "runs", "20261214_r2", "l0c_input"))


def fit_transform():
    m = colmap_io.ColmapModel.load(MODEL)
    frames = json.load(open(POSES))["A"]["frames"]
    by = {n: e for n, e in frames.items()}
    M, Q = [], []
    for img in m.images.values():
        e = by.get(img["name"])
        if e is None:
            continue
        M.append(m.pose(img)[2])
        Q.append(np.array(e["C"], float))
    R, t = kabsch(np.asarray(M), np.asarray(Q))
    res = np.linalg.norm((R @ np.asarray(M).T).T + t - np.asarray(Q), axis=1)
    return R, t, {"n": len(res), "P50": float(np.percentile(res, 50)),
                  "P90": float(np.percentile(res, 90)),
                  "max": float(res.max())}


def main():
    os.makedirs(OUT, exist_ok=True)
    R, t, res = fit_transform()
    M4 = np.eye(4)
    M4[:3, :3] = R
    M4[:3, 3] = t
    mesh = mesh_io.load_mesh(SRC, allow_degenerate=True)
    V = np.asarray(mesh["vertices"], np.float64)
    F = np.asarray(mesh["faces"], np.int64)
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    keep = area > 1e-12
    removed = int((~keep).sum())
    F = F[keep]
    ply = os.path.join(OUT, "target50_mesh_colmap.ply")
    with open(ply, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {len(V)}\n".encode())
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(F)}\n".encode())
        f.write(b"property list uchar int vertex_indices\nend_header\n")
        f.write(np.asarray(V, np.float32).tobytes())
        for a, b, c in F:
            f.write(struct.pack("<B3i", 3, int(a), int(b), int(c)))
    mesh2 = mesh_io.load_mesh(ply)
    digest = mesh_io.mesh_digest(mesh2)
    # Checkpoints: transformed mesh vertex vs the fitted local point is an
    # identity-by-construction check, not an independent control point.
    cp = []
    for idx in np.linspace(0, len(V) - 1, 3).astype(int):
        p = V[idx]
        cp.append({"mesh": [float(x) for x in p],
                   "model": [float(x) for x in (R @ p + t)]})
    manifest = {"meshes": {"A": {
        "path": ply, "digest": digest,
        "coordinate_frame": "colmap_model", "units": "m", "up_axis": "z",
        "transform": {"type": "matrix4", "matrix": M4.tolist()},
        "target_frame": "terra_local_metric (poses_local.json)",
        "transform_fit": {"model": MODEL, "poses": POSES, "residual_m": res,
                          "independent": False,
                          "note": "R,t fitted from all 1451 shared camera centres; "
                                  "residual is zero by construction and is not an "
                                  "independent control-point check."},
        "checkpoints": cp,
        "provenance": {"source": SRC, "degenerate_faces_removed": removed},
    }}}
    mp = os.path.join(OUT, "l0c_mesh_manifest.json")
    json.dump(manifest, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"ply": ply, "faces": len(F), "removed": removed,
                      "digest": digest, "manifest": mp,
                      "transform_residual_m": res}, indent=1))


if __name__ == "__main__":
    main()
