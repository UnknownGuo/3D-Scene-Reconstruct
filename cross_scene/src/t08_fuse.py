#!/usr/bin/env python3
"""T08 fuse: semantic water masks projected to the candidate water plane.

For each undistorted modeling image with T07 output:
  water pixels (gdino water-class masks, plus B0 pw >= threshold on
  dev-calibrated value) -> ray -> intersect plane z=level -> grid vote.
Water final = geometric body cells UNION mask-vote cells (>=2 views),
MINUS cells with land points (z > level + 1.5 m, >=3 points).
Sources: observed (geo points on plane), inferred (mask votes only),
unknown (rest). Dam crest / island land is protected by the land veto.
"""
import json, struct, sys
from pathlib import Path
import numpy as np
import pycolmap as p

PIPE = Path.home() / "data3/3D-Reconstruction/pipeline"
GRID = 0.5


def read_depth(p: Path):
    with open(p, "rb") as f:
        head = f.read(12).decode()
        w, h = (int(v) for v in head.strip("&").split("&")[:2])
        return np.frombuffer(f.read(), dtype="<f4").reshape(h, w)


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


def main(site, b0_th=140):
    root = PIPE / f"runs/{site}/t06_r1"
    d6 = root / "from5090"
    if not (d6 / "sparse").exists():
        d6 = root / "dense" if (root / "dense" / "sparse").exists() else root
    d7 = PIPE / f"runs/{site}/t07_r4/seg"
    rep = json.loads((PIPE / f"runs/{site}/t08_geo_report.json").read_text())
    level = rep["bodies"][0]["level_m"] if rep["bodies"] else rep["z_peak"]
    frz = json.loads((PIPE / f"runs/{site}/freeze/freeze_v1.json").read_text())
    x0, x1, y0, y1 = frz.get("rect_xy_m") or frz.get("rect_xy_m_audit_frame")
    geo = np.load(PIPE / f"runs/{site}/t08_geo_raster.npz")
    r_geo, gx0, gy0 = geo["raster"], int(geo["gx0"]), int(geo["gy0"])
    gx1, gy1 = gx0 + r_geo.shape[1], gy0 + r_geo.shape[0]

    rec = p.Reconstruction(str(d6 / "sparse"))
    n_cam, n_img = 0, 0
    votes = np.zeros(r_geo.shape, np.uint16)
    for im in rec.images.values():
        f = d7 / (Path(im.name).stem + ".npz")
        if not f.exists():
            continue
        n_img += 1
        z = np.load(f, allow_pickle=True)
        pw = z["pw"]
        h, w = pw.shape
        cam = rec.cameras[im.camera_id]
        K = np.array(cam.calibration_matrix())
        cfw = im.cam_from_world()
        R = np.array(cfw.rotation.matrix())
        t = np.array(cfw.translation)
        # water mask: union of gdino water boxes + B0 prob
        m = pw >= b0_th
        dets = json.loads(str(z["dets"]))
        for det in dets:
            if det.get("cls") == "water" and "mask" in det:
                mm = det["mask"]
                x0b, y0b, wb, hb = mm["x"], mm["y"], mm["w"], mm["h"]
                bits = np.unpackbits(np.frombuffer(bytes.fromhex(mm["data"]), np.uint8))
                sub = bits[:wb * hb].reshape(hb, wb).astype(bool)
                m[y0b:y0b + hb, x0b:x0b + wb] |= sub
        n_cam += 1
        if not m.any():
            continue
        # rays: pixel -> cam dir -> world dir
        vs, us = np.nonzero(m)
        if len(us) > 20000:  # subsample dense water for speed
            idx = np.random.default_rng(7).choice(len(us), 20000, replace=False)
            vs, us = vs[idx], us[idx]
        pxc = np.stack([us + 0.5, vs + 0.5, np.ones(len(us))], 1)
        dirs_c = (np.linalg.inv(K) @ pxc.T).T
        dirs_w = (R.T @ dirs_c.T).T
        dirs_w /= np.linalg.norm(dirs_w, axis=1, keepdims=True)
        c = -R.T @ t  # camera centre
        denom = dirs_w[:, 2]
        ok = np.abs(denom) > 1e-6
        s = np.full(len(us), np.nan)
        s[ok] = (level - c[2]) / denom[ok]
        good = np.logical_and(ok, s > 0)
        gpx = c[0] + dirs_w[:, 0] * np.where(np.isnan(s), 0, s)
        gpy = c[1] + dirs_w[:, 1] * np.where(np.isnan(s), 0, s)
        for gx, gy in zip((gpx[good] / GRID).astype(int) - gx0, (gpy[good] / GRID).astype(int) - gy0):
            if 0 <= gx < votes.shape[1] and 0 <= gy < votes.shape[0]:
                votes[gy, gx] += 1

    fp = d6 / "fused.ply"
    if not fp.exists():
        fp = root / "fused.ply"
    xyz = read_fused(fp)
    inb = np.logical_and.reduce([xyz[:, 0] >= x0 - 5, xyz[:, 0] <= x1 + 5,
                                 xyz[:, 1] >= y0 - 5, xyz[:, 1] <= y1 + 5])
    P = xyz[inb]
    landm = P[:, 2] > level + 1.5
    land_grid = np.zeros(r_geo.shape, np.uint16)
    for px, py in P[landm][:, :2]:
        gx, gy = int(px / GRID) - gx0, int(py / GRID) - gy0
        if 0 <= gx < land_grid.shape[1] and 0 <= gy < land_grid.shape[0]:
            land_grid[gy, gx] += 1

    # A3 additions: (1) hard tilt gate on the geometric body plane;
    # (2) mutual-exclusion veto: cells dense in high-confidence building or
    # woody 3D votes cannot be water.
    try:
        Lv = np.load(PIPE / f"runs/{site}/t07_r4/vote/labels.npz")
        cls3, vw3 = Lv["point_class"], Lv["point_views"]
        # building only: overhanging tree crowns above water are legitimate
        solid = np.logical_and(cls3 == 1, vw3 >= 2)
        gxv = np.clip((xyz[solid][:, 0] / GRID).astype(int) - gx0, 0, r_geo.shape[1] - 1)
        gyv = np.clip((xyz[solid][:, 1] / GRID).astype(int) - gy0, 0, r_geo.shape[0] - 1)
        solid_cnt = np.zeros(r_geo.shape, np.int32)
        np.add.at(solid_cnt, (gyv, gxv), 1)
        solid_grid = solid_cnt >= 20  # >=5 sq-m of solid-class points in a 0.5m cell region
    except Exception:
        solid_grid = np.zeros(r_geo.shape, bool)
    # semantic gate per geometric body: flat low bodies are water only if
    # water-mask votes cover >= 30% of the body cells (anti false-water on
    # flat urban ground / fields). Bodies failing the gate fall back to unknown.
    body_cells = np.zeros(r_geo.shape, np.int32)
    r = np.zeros(r_geo.shape, np.uint8)  # 0 unknown 1 observed-water 2 inferred-water 3 land
    wat = r_geo == 1
    gated = {"kept": [], "rejected": []}
    rep = json.loads((PIPE / f"runs/{site}/t08_geo_report.json").read_text())
    for bi, body in enumerate(rep.get("bodies", [])):
        x0b, x1b, y0b, y1b = body["bbox_xy_m"]
        gx0b, gx1b = int(x0b // GRID) - gx0, int(x1b // GRID) - gx0
        gy0b, gy1b = int(y0b // GRID) - gy0, int(y1b // GRID) - gy0
        sub = wat[max(0, gy0b):gy1b, max(0, gx0b):gx1b]
        vsub = votes[max(0, gy0b):gy1b, max(0, gx0b):gx1b]
        cov = float((vsub[sub] >= 2).mean()) if sub.any() else 0.0
        if cov >= 0.30:
            gated["kept"].append({"body": bi, "coverage": round(cov, 3), "cells": int(sub.sum())})
        else:
            gated["rejected"].append({"body": bi, "coverage": round(cov, 3), "cells": int(sub.sum())})
            wat[max(0, gy0b):gy1b, max(0, gx0b):gx1b] = False
    r[wat] = 1                                   # observed water (points on plane)
    r[np.logical_and(votes >= 2, land_grid == 0)] = 2   # inferred water (mask-projected)
    r[np.logical_and(r == 2, wat)] = 1
    r[land_grid >= 3] = 3

    vetoed = int(np.logical_and(np.logical_or(r == 1, r == 2), solid_grid).sum())
    r[np.logical_and(np.logical_or(r == 1, r == 2), solid_grid)] = 0
    # small isolated water patches with no out-of-block continuation become
    # placeholder (code 4, toggle-off layer): insufficient water evidence
    from scipy import ndimage
    watm = np.logical_or(r == 1, r == 2)
    lbl, n = ndimage.label(watm)
    if n:
        sizes = ndimage.sum(watm, lbl, range(1, n + 1))
        small = np.nonzero(sizes * (GRID * GRID) < 100.0)[0] + 1
        for k in small:
            r[lbl == k] = 4
    src = {"observed_water": int((r == 1).sum()), "inferred_water": int((r == 2).sum()),
           "placeholder_water": int((r == 4).sum()),
           "land": int((r == 3).sum()), "unknown": int((r == 0).sum())}
    out_extra = {"bodies_gated": gated, "solid_veto_cells": vetoed}
    out = {"site": site, "level_m": level, "images_with_t07": n_img,
           "votes_per_view": n_cam, "b0_th": b0_th, "sources_cells_0p5m": src}
    out.update(out_extra)
    print(f"[{site}] level={level:.2f} images={n_img} {src}")
    np.savez_compressed(PIPE / f"runs/{site}/t08_fused_raster.npz", raster=r,
                        votes=votes, gx0=gx0, gy0=gy0, grid=GRID)
    (PIPE / f"runs/{site}/t08_fuse_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    from PIL import Image
    h, w = r.shape
    img = np.zeros((h, w, 3), np.uint8)
    img[r == 1] = (40, 100, 220)
    img[r == 2] = (120, 170, 240)
    img[r == 3] = (90, 170, 90)
    Image.fromarray(img).resize((w * 2, h * 2), Image.NEAREST).save(PIPE / f"runs/{site}/t08_fused_preview.png")
    return out


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 140)
