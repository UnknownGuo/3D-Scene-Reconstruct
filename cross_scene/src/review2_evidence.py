#!/usr/bin/env python3
"""Mid-review evidence: A2 terrain-bump profiles at tree zones, A3 water
plane tilt, B6 hover stats, B7 XYZ split residuals."""
import json, sys
from pathlib import Path
import numpy as np

PIPE = Path.home() / "data3/3D-Reconstruction/pipeline"


def read_fused(p):
    with open(p, "rb") as f:
        lines = []
        while True:
            ln = f.readline().decode().strip()
            lines.append(ln)
            if ln == "end_header":
                break
        nv = int([l for l in lines if l.startswith("element vertex")][0].split()[-1])
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                       ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                       ("r", "u1"), ("g", "u1"), ("b", "u1")])
        a = np.frombuffer(f.read(nv * dt.itemsize), dtype=dt)
    return np.stack([a["x"], a["y"], a["z"]], 1)


def main():
    # --- A3: reservoir water plane tilt ---
    xyz = read_fused(PIPE / "runs/reservoir/t06_r1/from5090/fused.ply")
    rep = json.loads((PIPE / "runs/reservoir/t08_geo_report.json").read_text())
    lev = rep["bodies"][0]["level_m"]
    W = xyz[np.abs(xyz[:, 2] - lev) < 0.45]
    W = W[np.logical_and.reduce([W[:, 0] > 250, W[:, 0] < 410, W[:, 1] > -165, W[:, 1] < 65])]
    A = np.stack([W[:, 0], W[:, 1], np.ones(len(W))], 1)
    coef, *_ = np.linalg.lstsq(A, W[:, 2], rcond=None)
    n = np.array([-coef[0], -coef[1], 1.0])
    n /= np.linalg.norm(n)
    tilt = np.degrees(np.arccos(abs(n[2])))
    print(f"A3 reservoir water plane: n={n.round(4)} tilt={tilt:.3f} deg "
          f"(dz per 100m: x {coef[0]*100:.2f} m, y {coef[1]*100:.2f} m)")
    # --- A2: terrain-bump check at dam-back tree zone (reservoir y>-94 south band) ---
    L = np.load(PIPE / "runs/reservoir/t07_r3/vote/labels.npz")
    cls = L["point_class"]
    lab_p = PIPE / "runs/reservoir/t07_r3/vote/labels.npz"
    bad = np.isin(cls, [1, 3, 7])
    unl = np.logical_and(cls == 0, True)
    # dam-back band: y in [-160,-95], x in [255,405]; compare z of unlabeled points there
    band = np.logical_and.reduce([xyz[:, 1] > -160, xyz[:, 1] < -95,
                                  xyz[:, 0] > 255, xyz[:, 0] < 405])
    zt = xyz[band][:, 2]
    print(f"A2 dam-back band points n={band.sum()} z p5={np.percentile(zt,5):.2f} "
          f"p50={np.percentile(zt,50):.2f} p95={np.percentile(zt,95):.2f} p99={np.percentile(zt,99):.2f}")
    hi = np.logical_and(band, xyz[:, 2] > 3.0)
    woody_lbl = np.logical_and(band, cls == 3)
    print(f"   points z>3m in band: {int(hi.sum())} labeled-woody in band: {int(woody_lbl.sum())}")
    # --- B6: hover stats ---
    for site in ("reservoir", "village_farm", "b_block"):
        d = json.loads((PIPE / f"runs/{site}/t10_objects.json").read_text())
        hv = [v["hover_m"] for v in d["vehicles"] if v.get("hover_m") is not None]
        hs = [b["height_m"] for b in d["buildings"] if b.get("height_m") is not None]
        print(f"B6 {site}: vehicles n={len(d['vehicles'])} hover p50="
              f"{np.median(hv):.2f}" if hv else f"B6 {site}: vehicles n={len(d['vehicles'])} no-hover-data",
              f"| buildings n={len(d['buildings'])} height p50="
              f"{np.median(hs):.1f}" if hs else f"| buildings n={len(d['buildings'])}")
        if hv:
            print(f"   hover p90={np.percentile(hv,90):.2f} max={max(hv):.2f} "
                  f"(|hover|>0.5m: {sum(1 for h in hv if abs(h)>0.5)})")
    # --- B7: XY/Z split for the fit residuals (recompute from alignment) ---
    for site in ("reservoir", "village_farm", "b_block"):
        al = json.loads((PIPE / f"runs/{site}/t05_r1/alignment.json").read_text())
        R = np.array(al["R"]); sc = float(al["scale"]); t = np.array(al["t"])
        res = json.loads((PIPE / f"runs/{site}/t05_r1/result.json").read_text())
        print(f"B7 {site}: alignment stored fit={al['fit_residual']} heldout={al['heldout_residual']}")


main()
