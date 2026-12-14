#!/usr/bin/env python3
"""R5-A4: full C2 support table, all views, per-cell counts, 1/2/3 m sensitivity."""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import colmap_io  # noqa: E402

MODEL = r"D:\colmap_fullA\dense_2048\sparse"
WS = r"D:\colmap_fullA\dense_2048"
OUT = r"D:\colmap_fullA\T14\c2_r5"
X0, X1 = -26.1, 17.2
Y0, Y1 = 328.9, 349.2
Z0, Z1 = -108.3, -27.4
STEP = 1.0


def read_depth(path):
    with open(path, "rb") as f:
        raw = f.read()
    i = 0; parts = []
    while len(parts) < 3:
        j = raw.index(b"&", i); parts.append(int(raw[i:j])); i = j + 1
    w, h, c = parts
    a = np.frombuffer(raw[i:], "<f4").reshape(c, h, w)
    return a.transpose(1, 2, 0)[..., 0]


def surfaces():
    out = {}
    xs = np.arange(X0, X1 + 1e-6, STEP); zs = np.arange(Z0, Z1 + 1e-6, STEP)
    xx, zz = np.meshgrid(xs, zs)
    out["south"] = (np.stack([xx.ravel(), np.full(xx.size, Y0 - 0.05), zz.ravel()], 1), np.array([0, -1, 0.]))
    out["north"] = (np.stack([xx.ravel(), np.full(xx.size, Y1 + 0.05), zz.ravel()], 1), np.array([0, 1, 0.]))
    ys = np.arange(Y0, Y1 + 1e-6, STEP); zz2 = np.arange(Z0, Z1 + 1e-6, STEP)
    yy, zz3 = np.meshgrid(ys, zz2)
    out["west"] = (np.stack([np.full(yy.size, X0 - 0.05), yy.ravel(), zz3.ravel()], 1), np.array([-1, 0, 0.]))
    out["east"] = (np.stack([np.full(yy.size, X1 + 0.05), yy.ravel(), zz3.ravel()], 1), np.array([1, 0, 0.]))
    yy4, xx4 = np.meshgrid(ys, xs)
    out["roof"] = (np.stack([xx4.ravel(), yy4.ravel(), np.full(xx4.size, Z1 + 0.05)], 1), np.array([0, 0, 1.]))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    m = colmap_io.ColmapModel.load(MODEL)
    dep = os.path.join(WS, "stereo", "depth_maps")
    paths = {f[:-len(".geometric.bin")]: os.path.join(dep, f)
             for f in os.listdir(dep) if f.endswith(".geometric.bin")}
    surf = surfaces()
    hits = {k: {t: np.zeros(len(P), np.int32) for t in (1.0, 2.0, 3.0)}
            for k, (P, n) in surf.items()}
    rows = []
    for img in m.images.values():
        name = img["name"]
        if name not in paths:
            continue
        dm = read_depth(paths[name]); cam = m.camera_for_image(img)
        R, t, C = m.pose(img)
        rec = {"image": name, "camera_C": [round(float(x), 2) for x in C]}
        for kind, (P, normal) in surf.items():
            center = P.mean(0)
            facing = float(np.dot(normal, C - center)) > 0
            if not facing:
                rec[kind] = {"facing": False}
                continue
            uv, z = m.project(img, P)
            s = dm.shape[1] / float(cam["width"])
            u = np.round(uv[:, 0] * s).astype(int); v = np.round(uv[:, 1] * s).astype(int)
            inside = (z > 0) & (u >= 0) & (u < dm.shape[1]) & (v >= 0) & (v < dm.shape[0])
            d = np.full(len(P), np.nan)
            d[inside] = dm[v[inside], u[inside]]
            rec[kind] = {"facing": True, "in_frame_cells": int(inside.sum()),
                         "grazing": bool(inside.any() and np.median(
                             np.abs(np.sum((C - P[inside]) * normal, 1)) /
                             np.linalg.norm(C - P[inside], axis=1)) < 0.17)}
            for tol in (1.0, 2.0, 3.0):
                valid = inside & np.isfinite(d) & (d > 0) & (np.abs(d - z) < tol)
                hits[kind][tol] += valid
                rec[kind][f"valid_{int(tol)}m"] = int(valid.sum())
        rows.append(rec)
    summary = {"model": MODEL, "workspace": WS, "bbox": [X0, Y0, Z0, X1, Y1, Z1],
               "step_m": STEP, "views_total": len(rows), "surfaces": {}}
    for kind, (P, n) in surf.items():
        s = {"cells": int(len(P)), "views_tested": len(rows), "views_facing": 0,
             "views_in_frame": 0, "views_valid_3m": 0, "views_grazing": 0}
        for r in rows:
            q = r.get(kind, {})
            if q.get("facing"):
                s["views_facing"] += 1
                s["views_in_frame"] += int(q.get("in_frame_cells", 0) > 0)
                s["views_valid_3m"] += int(q.get("valid_3m", 0) > 0)
                s["views_grazing"] += int(q.get("grazing", False))
        for tol in (1.0, 2.0, 3.0):
            s[f"cells_ge1_{int(tol)}m"] = int((hits[kind][tol] >= 1).sum())
            s[f"cells_ge3_{int(tol)}m"] = int((hits[kind][tol] >= 3).sum())
            s[f"coverage_ge1_{int(tol)}m"] = round(float((hits[kind][tol] >= 1).mean()), 4)
            s[f"coverage_ge3_{int(tol)}m"] = round(float((hits[kind][tol] >= 3).mean()), 4)
        summary["surfaces"][kind] = s
        with open(os.path.join(OUT, f"cells_{kind}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["x", "y", "z", "hits_1m", "hits_2m", "hits_3m"])
            for i in range(len(P)):
                w.writerow([*[round(float(x), 3) for x in P[i]],
                            int(hits[kind][1.0][i]), int(hits[kind][2.0][i]), int(hits[kind][3.0][i])])
    json.dump(summary, open(os.path.join(OUT, "C2_full_support.json"), "w"), ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "per_view.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "surface", "facing", "in_frame_cells", "valid_1m", "valid_2m", "valid_3m", "grazing"])
        for r in rows:
            for kind in surf:
                q = r.get(kind, {})
                if q.get("facing"):
                    w.writerow([r["image"], kind, 1, q["in_frame_cells"], q["valid_1m"],
                                q["valid_2m"], q["valid_3m"], int(q["grazing"])])
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
