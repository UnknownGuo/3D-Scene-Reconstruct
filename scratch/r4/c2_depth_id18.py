#!/usr/bin/env python3
"""C2: geometric-depth coverage on the id18 building surfaces, not whole images."""
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import colmap_io  # noqa: E402

MODEL = os.environ.get("C2_MODEL", "/home/guo/data2/colmap_dense/colmap80_2048/sparse")
WS = os.environ.get("C2_WS", "/home/guo/data2/colmap_dense/target50_2048,"
                    "/home/guo/data2/colmap_dense/colmap80_2048").split(",")
OUT_NAME = os.environ.get("C2_OUT", "C2_depth_id18.json")
OUT = os.path.join(REPO, "runs", "r4", "T15_geometry_diagnosis")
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


def surface_grid(kind):
    if kind == "south":
        xs = np.arange(X0, X1 + 1e-6, STEP); zs = np.arange(Z0, Z1 + 1e-6, STEP)
        xx, zz = np.meshgrid(xs, zs)
        return np.stack([xx.ravel(), np.full(xx.size, Y0 - 0.05), zz.ravel()], 1), (0, -1, 0)
    if kind == "north":
        xs = np.arange(X0, X1 + 1e-6, STEP); zs = np.arange(Z0, Z1 + 1e-6, STEP)
        xx, zz = np.meshgrid(xs, zs)
        return np.stack([xx.ravel(), np.full(xx.size, Y1 + 0.05), zz.ravel()], 1), (0, 1, 0)
    if kind == "west":
        ys = np.arange(Y0, Y1 + 1e-6, STEP); zs = np.arange(Z0, Z1 + 1e-6, STEP)
        yy, zz = np.meshgrid(ys, zs)
        return np.stack([np.full(yy.size, X0 - 0.05), yy.ravel(), zz.ravel()], 1), (-1, 0, 0)
    if kind == "east":
        ys = np.arange(Y0, Y1 + 1e-6, STEP); zs = np.arange(Z0, Z1 + 1e-6, STEP)
        yy, zz = np.meshgrid(ys, zs)
        return np.stack([np.full(yy.size, X1 + 0.05), yy.ravel(), zz.ravel()], 1), (1, 0, 0)
    xs = np.arange(X0, X1 + 1e-6, STEP); ys = np.arange(Y0, Y1 + 1e-6, STEP)
    xx, yy = np.meshgrid(xs, ys)
    return np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, Z1 + 0.05)], 1), (0, 0, 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    m = colmap_io.ColmapModel.load(MODEL)
    depth_paths = {}
    for ws in WS:
        d = os.path.join(ws, "stereo", "depth_maps")
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.endswith(".geometric.bin"):
                depth_paths.setdefault(f[:-len(".geometric.bin")], os.path.join(d, f))
    surfaces = {k: surface_grid(k) for k in ("south", "north", "west", "east", "roof")}
    stats = {k: {"cells": len(p), "hits": np.zeros(len(p), np.int32),
                 "views": 0, "fractions": []} for k, (p, n) in surfaces.items()}
    per_view = []
    for img in m.images.values():
        name = img["name"]
        if name not in depth_paths:
            continue
        dm = read_depth(depth_paths[name])
        cam = m.camera_for_image(img)
        R, t, C = m.pose(img)
        row = {"image": name, "depth_map": depth_paths[name].split("/")[-3], "faces": {}}
        any_valid = False
        for kind, (P, normal) in surfaces.items():
            center = P.mean(0)
            if np.dot(np.asarray(normal, float), C - center) <= 0:
                continue
            uv, z = m.project(img, P)
            s = dm.shape[1] / float(cam["width"])
            u = np.round(uv[:, 0] * s).astype(int); v = np.round(uv[:, 1] * s).astype(int)
            inside = (z > 0) & (u >= 0) & (u < dm.shape[1]) & (v >= 0) & (v < dm.shape[0])
            d = np.full(len(P), np.nan)
            d[inside] = dm[v[inside], u[inside]]
            valid = inside & np.isfinite(d) & (d > 0) & (np.abs(d - z) < 3.0)
            frac = float(valid.sum() / max(inside.sum(), 1))
            stats[kind]["views"] += 1
            stats[kind]["fractions"].append(frac)
            stats[kind]["hits"][valid] += 1
            row["faces"][kind] = {"projected": int(inside.sum()),
                                  "valid": int(valid.sum()),
                                  "fraction": round(frac, 4)}
            any_valid |= valid.any()
        if any_valid:
            per_view.append(row)
    summary = {"bbox": [X0, Y0, Z0, X1, Y1, Z1], "step_m": STEP,
               "depth_workspaces": WS, "surfaces": {}}
    for kind, s in stats.items():
        f = np.asarray(s["fractions"]) if s["fractions"] else np.zeros(0)
        summary["surfaces"][kind] = {
            "cells": int(s["cells"]),
            "views": int(s["views"]),
            "median_view_fraction": round(float(np.median(f)), 4) if len(f) else None,
            "p90_view_fraction": round(float(np.percentile(f, 90)), 4) if len(f) else None,
            "max_view_fraction": round(float(f.max()), 4) if len(f) else None,
            "cells_seen_ge1": int((s["hits"] >= 1).sum()),
            "cells_seen_ge3": int((s["hits"] >= 3).sum()),
            "cell_coverage_ge1": round(float((s["hits"] >= 1).mean()), 4),
            "cell_coverage_ge3": round(float((s["hits"] >= 3).mean()), 4),
        }
    summary["views_with_any_valid_surface"] = len(per_view)
    summary["per_view"] = sorted(per_view, key=lambda r: -sum(
        f["valid"] for f in r["faces"].values()))[:60]
    json.dump(summary, open(os.path.join(OUT, OUT_NAME), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_view"},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
