#!/usr/bin/env python3
"""R5-A4: full C2 support table, all views, per-cell counts, 1/2/3 m sensitivity."""
import csv
import hashlib
from pathlib import Path
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "pipeline"))
import colmap_io  # noqa: E402

MODEL = os.environ.get("C2_MODEL", "/home/guo/data2/colmap_dense/fullA_2048/sparse")
WS = os.environ.get("C2_WS", "/home/guo/data2/colmap_dense/fullA_2048")
OUT = os.environ.get("C2_OUTDIR", os.path.join(os.path.dirname(HERE), "..", "runs", "r5", "A4"))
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


def direction_pair_count(point, camera_centers, min_angle_deg=10.0, min_baseline_m=3.0):
    """Number of observed views participating in a valid per-cell direction pair."""
    C = np.asarray(camera_centers, dtype=float).reshape(-1, 3)
    if len(C) < 2:
        return 0
    v = C - np.asarray(point, dtype=float)
    norms = np.linalg.norm(v, axis=1)
    good = norms > 1e-9
    C, v, norms = C[good], v[good], norms[good]
    v /= norms[:, None]
    supported = np.zeros(len(C), bool)
    threshold = np.cos(np.deg2rad(min_angle_deg))
    for i in range(len(C)):
        baseline = np.linalg.norm(C[i+1:] - C[i], axis=1)
        angle_cos = np.clip(v[i+1:] @ v[i], -1.0, 1.0)
        pair = (baseline >= min_baseline_m) & (angle_cos <= threshold)
        if pair.any():
            supported[i] = True
            supported[i+1:][pair] = True
    return int(supported.sum())


def main():
    for name in ("images.bin", "cameras.bin"):
        if not (Path(WS) / "sparse" / name).samefile(Path(MODEL) / name):
            if hashlib.sha256((Path(WS)/"sparse"/name).read_bytes()).digest() != hashlib.sha256((Path(MODEL)/name).read_bytes()).digest():
                raise ValueError(f"workspace/model mismatch: {name}")
    fusion_cfg = os.path.join(WS, "stereo", "fusion.cfg")
    if not os.path.isfile(fusion_cfg):
        raise FileNotFoundError(f"frozen reference list missing: {fusion_cfg}")
    with open(fusion_cfg, encoding="utf-8") as f:
        expected = [line.strip() for line in f if line.strip()]
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("empty or duplicate entries in frozen fusion.cfg")
    m = colmap_io.ColmapModel.load(MODEL)
    dep = os.path.join(WS, "stereo", "depth_maps")
    paths = {f[:-len(".geometric.bin")]: os.path.join(dep, f)
             for f in os.listdir(dep) if f.endswith(".geometric.bin")}
    model_names = {img["name"] for img in m.images.values()}
    if not set(expected).issubset(model_names):
        raise ValueError(f"fusion.cfg/model mismatch: missing_model={sorted(set(expected)-model_names)[:5]}")
    if not set(expected).issubset(set(paths)):
        raise ValueError(f"fusion.cfg/geometric depth mismatch: missing_depth={sorted(set(expected)-set(paths))[:5]}")
    paths = {name: paths[name] for name in expected}
    if sum(img["name"] in paths for img in m.images.values()) != len(expected):
        raise ValueError("duplicated reference in model")
    os.makedirs(OUT, exist_ok=False)
    surf = surfaces()
    hits = {k: {t: np.zeros(len(P), np.int32) for t in (1.0, 2.0, 3.0)}
            for k, (P, n) in surf.items()}
    rows = []
    camera_hits = {k: {t: [[] for _ in range(len(P))] for t in (1.0, 2.0, 3.0)}
                   for k, (P, n) in surf.items()}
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
                rec[kind] = {"facing": False, "in_frame_cells": 0,
                             "valid_1m": 0, "valid_2m": 0, "valid_3m": 0,
                             "grazing": False}
                continue
            uv, z = m.project(img, P)
            sx = dm.shape[1] / float(cam["width"])
            sy = dm.shape[0] / float(cam["height"])
            u = np.round(uv[:, 0] * sx).astype(int); v = np.round(uv[:, 1] * sy).astype(int)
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
                for idx in np.flatnonzero(valid):
                    camera_hits[kind][tol][idx].append(C.copy())
                rec[kind][f"valid_{int(tol)}m"] = int(valid.sum())
        rows.append(rec)
    summary = {"model": MODEL, "workspace": WS, "bbox": [X0, Y0, Z0, X1, Y1, Z1],
               "reference_sha256": hashlib.sha256(Path(fusion_cfg).read_bytes()).hexdigest(),
               "direction_pair_min_angle_deg": 10.0, "direction_pair_min_baseline_m": 3.0,
               "diagnostic_only": True, "step_m": STEP, "views_total": len(rows), "surfaces": {}}
    for kind, (P, n) in surf.items():
        s = {"cells": int(len(P)), "views_tested": len(rows), "views_facing": 0,
             "views_in_frame": 0, "views_valid_3m": 0, "views_grazing": 0}
        for r in rows:
            q = r.get(kind, {})
            s["views_facing"] += int(q.get("facing", False))
            s["views_in_frame"] += int(q.get("in_frame_cells", 0) > 0)
            s["views_valid_3m"] += int(q.get("valid_3m", 0) > 0)
            s["views_grazing"] += int(q.get("grazing", False))
        directions = {}
        for tol in (1.0, 2.0, 3.0):
            s[f"cells_ge1_{int(tol)}m"] = int((hits[kind][tol] >= 1).sum())
            s[f"cells_ge3_{int(tol)}m"] = int((hits[kind][tol] >= 3).sum())
            dir_counts = np.fromiter((direction_pair_count(P[i], camera_hits[kind][tol][i])
                                      for i in range(len(P))), dtype=np.int32, count=len(P))
            directions[tol] = dir_counts
            s[f"cells_views_ge3_dir2_{int(tol)}m"] = int(((hits[kind][tol] >= 3) & (dir_counts >= 2)).sum())
            s[f"coverage_ge1_{int(tol)}m"] = round(float((hits[kind][tol] >= 1).mean()), 4)
            s[f"coverage_ge3_{int(tol)}m"] = round(float((hits[kind][tol] >= 3).mean()), 4)
        summary["surfaces"][kind] = s
        with open(os.path.join(OUT, f"cells_{kind}.csv"), "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n"); w.writerow(["x", "y", "z", "hits_1m", "hits_2m", "hits_3m", "dirviews_1m", "dirviews_2m", "dirviews_3m"])
            for i in range(len(P)):
                dv = [int(directions[t][i]) for t in (1.0, 2.0, 3.0)]
                w.writerow([*[round(float(x), 3) for x in P[i]],
                            int(hits[kind][1.0][i]), int(hits[kind][2.0][i]), int(hits[kind][3.0][i]), *dv])
    json.dump(summary, open(os.path.join(OUT, "C2_full_support.json"), "w"), ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "per_view.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image", "surface", "facing", "in_frame_cells", "valid_1m", "valid_2m", "valid_3m", "grazing"])
        for r in rows:
            for kind in surf:
                q = r.get(kind, {})
                w.writerow([r["image"], kind, int(q.get("facing", False)),
                            q.get("in_frame_cells", 0), q.get("valid_1m", 0),
                            q.get("valid_2m", 0), q.get("valid_3m", 0),
                            int(q.get("grazing", False))])
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
