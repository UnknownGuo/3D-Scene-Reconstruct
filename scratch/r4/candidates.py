#!/usr/bin/env python3
"""Enumerate building candidates around the playground from COLMAP sparse points."""
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import colmap_io  # noqa: E402

MODEL = "/home/guo/data2/colmap_dense/colmap80_2048/sparse"
POSES = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/gate3/poses_local.json"
WS = "/home/guo/data2/colmap_dense/target50_2048"
TARGET = np.array([-25.8, 366.2, -71.2])


def read_depth(path):
    raw = open(path, "rb").read()
    i = 0; parts = []
    while len(parts) < 3:
        j = raw.index(b"&", i); parts.append(int(raw[i:j])); i = j + 1
    w, h, c = parts
    # channel-planar (COLMAP Mat)
    a = np.frombuffer(raw[i:], "<f4").reshape(c, h, w)
    return a.transpose(1, 2, 0)


def main():
    m = colmap_io.ColmapModel.load(MODEL)
    poses = json.load(open(POSES))["A"]
    # Playground 3D from the near-nadir 0729 depth at the old target pixel.
    name = "DJI_20260730091240_0729.JPG"
    img = m.by_name[name]
    cam = m.camera_for_image(img)
    uv, z = m.project(img, TARGET[None, :])
    d = read_depth(os.path.join(WS, "stereo", "depth_maps", name + ".geometric.bin"))[..., 0]
    du = int(round(uv[0, 0] * d.shape[1] / cam["width"]))
    dv = int(round(uv[0, 1] * d.shape[0] / cam["height"]))
    win = d[max(0, dv - 5):dv + 6, max(0, du - 5):du + 6]
    win = win[np.isfinite(win) & (win > 0)]
    depth = float(np.median(win)) if len(win) else None
    # Playground is a ground surface: use the old XY (it projects onto the
    # playground in near-nadir views) and the local ground percentile.
    pts_all = np.asarray([p["xyz"] for p in m.points3D.values()])
    near = pts_all[np.linalg.norm(pts_all[:, :2] - TARGET[:2], axis=1) < 30]
    ground_z = float(np.percentile(near[:, 2], 2)) if len(near) else float(pts_all[:, 2].min())
    ground = np.array([TARGET[0], TARGET[1], ground_z])
    print("playground depth", depth, "ground", ground.round(2), "near_pts", len(near))
    # Candidate building points: sparse points above ground+4 m within 90 m.
    pts = np.asarray([p["xyz"] for p in m.points3D.values()])
    dxy = np.linalg.norm(pts[:, :2] - ground[:2], axis=1)
    sel = (dxy < 120) & (pts[:, 2] > ground[2] + 15) & (pts[:, 2] < ground[2] + 90)
    P = pts[sel]
    if len(P) == 0:
        raise SystemExit("no candidate points; check ground/percentile")
    print("candidate points", len(P), "z", P[:, 2].min().round(1), P[:, 2].max().round(1))
    # Simple grid clustering in XY at 2 m, then connected components (4-neigh).
    cell = 2.0
    x0, y0 = P[:, 0].min() - cell, P[:, 1].min() - cell
    ix = ((P[:, 0] - x0) / cell).astype(int); iy = ((P[:, 1] - y0) / cell).astype(int)
    nx, ny = ix.max() + 2, iy.max() + 2
    grid = np.zeros((ny, nx), bool)
    grid[iy, ix] = True
    import cv2
    n, lab = cv2.connectedComponents(grid.astype(np.uint8), connectivity=8)
    comps = []
    for k in range(1, n):
        ys, xs = np.where(lab == k)
        if len(xs) < 10:
            continue
        cx = x0 + (xs + 0.5) * cell; cy = y0 + (ys + 0.5) * cell
        mask = lab[iy, ix] == k
        zz = P[mask, 2]
        comps.append({"id": int(k), "cells": int(len(xs)),
                      "centroid": [round(float(cx.mean()), 1), round(float(cy.mean()), 1)],
                      "bbox": [round(float(cx.min()), 1), round(float(cy.min()), 1),
                               round(float(cx.max()), 1), round(float(cy.max()), 1)],
                      "z": [round(float(zz.min()), 1), round(float(zz.max()), 1)],
                      "points": int(mask.sum())})
    comps.sort(key=lambda c: -c["points"])
    out = {"playground": ground.tolist(), "playground_depth": depth,
           "camera": name, "components": comps[:25]}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(os.path.join(REPO, "runs", "r4", "taskB", "candidates.json"), "w"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
