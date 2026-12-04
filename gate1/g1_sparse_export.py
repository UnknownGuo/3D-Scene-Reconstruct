#!/usr/bin/env python3
"""Gate1 产出 — 04_sparse_preview.ply：稀疏点云（RGB）+ 相机位置（红色十字线段）。"""
import argparse
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate0"))
from run_meta import collect, save  # noqa: E402
from g1_model_io import read_points3D_bin, camera_centers  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=800000)
    args = ap.parse_args()
    meta = collect("g1_sparse_export", extra={"args": vars(args)})
    pts = read_points3D_bin(os.path.join(args.model, "points3D.bin"))
    C, _ = camera_centers(args.model)
    items = list(pts.items())
    if len(items) > args.limit:
        idx = np.random.default_rng(0).choice(len(items), args.limit, replace=False)
        items = [items[i] for i in idx]
    with open(args.out, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        n = len(items) + len(C) * 6
        f.write(f"element vertex {n}\n".encode())
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        f.write(b"property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        buf = bytearray()
        for _, p in items:
            buf += struct.pack("<fffBBB", *p["xyz"], *p["rgb"])
        for c in C.values():
            for e in (np.array([1, 0, 0]), np.array([-1, 0, 0]), np.array([0, 1, 0]),
                      np.array([0, -1, 0]), np.array([0, 0, 1]), np.array([0, 0, -1])):
                buf += struct.pack("<fffBBB", *(c + 1.5 * e), 255, 0, 0)
        f.write(bytes(buf))
    meta["n_points"] = len(items)
    meta["n_cameras"] = len(C)
    save(meta, os.path.join(os.path.dirname(args.out), "run_meta_sparse_export.json"))
    print(f"[sparse] {args.out}: {len(items)} pts + {len(C)} cam markers", flush=True)


if __name__ == "__main__":
    main()
