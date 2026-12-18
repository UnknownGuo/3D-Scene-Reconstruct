#!/usr/bin/env python3
"""T08 geometric water-land pre-pass (deterministic)."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

GRID = 0.5


def read_fused(p: Path):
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


def grid_components(xy, cell=1.0):
    cells = {(int(x // cell), int(y // cell)) for x, y in xy}
    comp, cid = {}, 0
    for c in cells:
        if c in comp:
            continue
        stack, comp[c] = [c], cid
        while stack:
            cx, cy = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (cx + dx, cy + dy)
                    if n in cells and n not in comp:
                        comp[n] = cid
                        stack.append(n)
        cid += 1
    return comp, cid


def main(site, rect):
    pipe = Path.home() / "data3/3D-Reconstruction/pipeline"
    xyz = read_fused(pipe / f"runs/{site}/t06_r1/from5090/fused.ply")
    x0, x1, y0, y1 = rect
    m = np.logical_and.reduce([xyz[:, 0] >= x0 - 5, xyz[:, 0] <= x1 + 5,
                              xyz[:, 1] >= y0 - 5, xyz[:, 1] <= y1 + 5])
    P = xyz[m]
    print(f"[{site}] fused in-block+5m: {len(P)}")
    z = P[:, 2]
    lo, hi = np.percentile(z, 1), np.percentile(z, 60)
    hist, edges = np.histogram(z[np.logical_and(z >= lo, z <= hi)], bins=60)
    k = int(np.argmax(hist))
    z_peak = 0.5 * (edges[k] + edges[k + 1])
    print(f"  dominant low flat mode z={z_peak:.2f}")
    band = np.abs(z - z_peak) < 0.45
    W = P[band]
    print(f"  flat band pts: {len(W)} ({100*band.mean():.1f}%)")
    comp, nc = grid_components(W[:, :2], 1.0)
    bodies = defaultdict(list)
    for c, cid in comp.items():
        bodies[cid].append(c)
    out = {"site": site, "z_peak": round(float(z_peak), 3), "bodies": []}
    land = P[z > z_peak + 1.5]
    for cid, cells in sorted(bodies.items(), key=lambda kv: -len(kv[1]))[:6]:
        if len(cells) < 200:
            continue
        gridset = set(cells)
        sel = np.array([comp.get((int(px), int(py))) == cid for px, py in W[:, :2]])
        zs = W[sel][:, 2]
        lev = float(np.median(zs))
        mad = float(np.median(np.abs(zs - lev)))
        shore = []
        for px, py, pz in land:
            if (int(px), int(py)) in gridset:
                shore.append(pz)
        shore = np.array(shore) if shore else np.array([np.nan])
        ca = np.array(cells)
        out["bodies"].append({
            "cells_1m": len(cells), "points": int(sel.sum()),
            "level_m": round(lev, 3), "mad_m": round(mad, 3),
            "shore_contact_n": int(len(shore)),
            "shore_z_p50": round(float(np.nanmedian(shore)), 2),
            "bbox_xy_m": [int(ca[:, 0].min()), int(ca[:, 0].max() + 1),
                          int(ca[:, 1].min()), int(ca[:, 1].max() + 1)]})
        print(f"  body {cid}: cells={len(cells)} pts={int(sel.sum())} level={lev:.2f} "
              f"mad={mad:.2f} shoreN={len(shore)} shoreP50={np.nanmedian(shore):.2f}")
    gx0, gx1 = int(x0 // GRID), int(x1 // GRID) + 1
    gy0, gy1 = int(y0 // GRID), int(y1 // GRID) + 1
    r = np.zeros((gy1 - gy0, gx1 - gx0), np.uint8)
    for px, py in W[:, :2]:
        gx, gy = int(px // GRID) - gx0, int(py // GRID) - gy0
        if 0 <= gx < r.shape[1] and 0 <= gy < r.shape[0]:
            r[gy, gx] = 1
    for px, py, pz in P:
        if pz > z_peak + 1.0:
            gx, gy = int(px // GRID) - gx0, int(py // GRID) - gy0
            if 0 <= gx < r.shape[1] and 0 <= gy < r.shape[0]:
                r[gy, gx] = 2
    from scipy.ndimage import binary_dilation
    wat = binary_dilation(r == 1, iterations=2)
    r[np.logical_and(r == 0, wat)] = 1
    np.savez_compressed(pipe / f"runs/{site}/t08_geo_raster.npz", raster=r, gx0=gx0, gy0=gy0, grid=GRID)
    out["raster_counts"] = {"water": int((r == 1).sum()), "land": int((r == 2).sum()),
                            "unknown": int((r == 0).sum())}
    d = pipe / f"runs/{site}"
    (d / "t08_geo_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    from PIL import Image
    h, w = r.shape
    img = np.zeros((h, w, 3), np.uint8)
    img[r == 1] = (60, 120, 230)
    img[r == 2] = (90, 170, 90)
    img[r == 0] = (40, 40, 44)
    Image.fromarray(img).resize((w * 2, h * 2), Image.NEAREST).save(d / "t08_geo_preview.png")
    print(f"  raster: {out['raster_counts']}")
    return out


if __name__ == "__main__":
    site = sys.argv[1]
    frz = json.loads((Path.home() / f"data3/3D-Reconstruction/pipeline/runs/{site}/freeze/freeze_v1.json").read_text())
    rect = frz.get("rect_xy_m") or frz.get("rect_xy_m_audit_frame")
    main(site, rect)
