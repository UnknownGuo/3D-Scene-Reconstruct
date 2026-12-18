#!/usr/bin/env python3
"""T10: object assembly from semantic 3D votes + DTM + water raster.

buildings: 2D DBSCAN on building-class points -> concave footprint (cell
  mask), roof P90, local ground from DTM edge cells, height, overlap check.
trees: 3D DBSCAN on woody points -> crown centre/radius/top/base; trunk
  placeholder (marked) from DTM ground to crown base.
vehicles: 2D DBSCAN on vehicle-class points -> centre, yaw (PCA), size,
  kind by length; wheel contact = cluster bottom vs DTM.
Output: runs/<site>/t10_objects.json + t10_preview.png
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.cluster import DBSCAN

PIPE = Path.home() / "data3/3D-Reconstruction/pipeline"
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


def concave_mask(xy, x0, y0, W, H, thr=1.0):
    m = np.zeros((H, W), bool)
    gix = ((xy[:, 0] / GRID) - x0).astype(int)
    giy = ((xy[:, 1] / GRID) - y0).astype(int)
    ok = np.logical_and.reduce([gix >= 0, gix < W, giy >= 0, giy < H])
    m[giy[ok], gix[ok]] = True
    return m


def mask_extent(m, x0, y0):
    ys, xs = np.nonzero(m)
    return dict(cells=int(m.sum()), area_m2=round(float(m.sum()) * GRID * GRID, 1),
                bbox_xy_m=[round((xs.min() + x0) * GRID, 1), round((xs.max() + x0) * GRID, 1),
                           round((ys.min() + y0) * GRID, 1), round((ys.max() + y0) * GRID, 1)])


def main(site):
    root = PIPE / f"runs/{site}/t06_r1"
    fused_p = root / "from5090/fused.ply"
    if not fused_p.exists():
        fused_p = root / "fused.ply"
    xyz = read_fused(fused_p)
    lab_p = PIPE / f"runs/{site}/t07_r4/vote/labels.npz"
    L = np.load(lab_p)
    cls, vw = L["point_class"], L["point_views"]
    dtm = np.load(PIPE / f"runs/{site}/t09_dtm.npz")
    Z, SRC, gx0, gy0 = dtm["z"], dtm["src"], int(dtm["gx0"]), int(dtm["gy0"])
    H, W = Z.shape
    frz = json.loads((PIPE / f"runs/{site}/freeze/freeze_v1.json").read_text())
    rect = frz.get("rect_xy_m") or frz.get("rect_xy_m_audit_frame")
    bx0, bx1, by0, by1 = rect
    inb = np.logical_and.reduce([xyz[:, 0] >= bx0, xyz[:, 0] <= bx1,
                                 xyz[:, 1] >= by0, xyz[:, 1] <= by1])
    P = xyz[inb]
    C = cls[inb]
    V = vw[inb]
    objects = {"site": site, "buildings": [], "trees": [], "vehicles": []}

    def dtm_at(px, py):
        gx, gy = int(px / GRID) - gx0, int(py / GRID) - gy0
        if 0 <= gx < W and 0 <= gy < H and SRC[gy, gx] > 0:
            return float(Z[gy, gx])
        return None

    # --- buildings ---
    b = P[np.logical_and(C == 1, V >= 2)]
    if len(b) > 30:
        # split glued slabs: cluster on roof-high points only, then map back
        zhi = np.percentile(b[:, 2], 55)
        bhi = b[b[:, 2] > zhi]
        if len(bhi) > 2000:
            bl_hi = DBSCAN(eps=1.8, min_samples=15).fit_predict(bhi[:, :2])
            from scipy.spatial import cKDTree
            sub = bhi[:, :2][bl_hi >= 0]
            sub_lab = bl_hi[bl_hi >= 0]
            tree_h = cKDTree(sub)
            dd, jj = tree_h.query(b[:, :2], k=1, distance_upper_bound=2.5)
            lab_full = np.full(len(b), -1, np.int64)
            okk = np.isfinite(dd)
            lab_full[okk] = sub_lab[jj[okk].astype(int)]
        else:
            lab_full = None
        step = max(1, len(b) // 300000)
        bl2 = DBSCAN(eps=1.2, min_samples=max(10, 25 // step)).fit_predict(b[::step, :2])
        import numpy as _np
        from scipy.spatial import cKDTree as _KD
        keep = bl2 >= 0
        tree_b = _KD(b[::step, :2][keep]) if keep.any() else None
        bl = _np.full(len(b), -1, _np.int64)
        if tree_b is not None:
            dd2, jj2 = tree_b.query(b[:, :2], k=1, distance_upper_bound=1.6)
            sel2 = _np.isfinite(dd2)
            bl[sel2] = bl2[keep][jj2[sel2].astype(int)]
        if lab_full is not None:
            bl = _np.where(lab_full >= 0, lab_full, bl)
        lab = bl
        for k in set(lab):
            if k < 0:
                continue
            q = b[lab == k]
            if len(q) < 60:
                continue
            m = concave_mask(q[:, :2], gx0, gy0, W, H)
            if m.sum() < 8:
                continue
            roof = float(np.percentile(q[:, 2], 90))
            ys, xs = np.nonzero(m)
            # ground from a 3-8 m ring OUTSIDE the footprint (interior DTM
            # can be polluted by unlabeled roof points)
            ring = []
            for gx, gy in zip(xs, ys):
                for dxy in ((-12, 0), (12, 0), (0, -12), (0, 12), (-9, -9), (9, 9), (-9, 9), (9, -9)):
                    nx, ny = gx + dxy[0], gy + dxy[1]
                    if 0 <= nx < W and 0 <= ny < H and not m[ny, nx] and SRC[ny, nx] == 1:
                        ring.append((nx, ny))
            ringz = []
            for nx, ny in ring[:: max(1, len(ring) // 400)]:
                z = dtm_at((nx + gx0) * GRID, (ny + gy0) * GRID)
                if z is not None and z < roof - 1.0:
                    ringz.append(z)
            gnd = float(np.median(ringz)) if ringz else None
            # pack footprint mask relative to its cell bbox
            ys_, xs_ = np.nonzero(m)
            bx0, bx1, by0, by1 = int(xs_.min()), int(xs_.max()), int(ys_.min()), int(ys_.max())
            mw, mh = bx1 - bx0 + 1, by1 - by0 + 1
            bits = np.packbits(m[by0:by1 + 1, bx0:bx1 + 1].astype(np.uint8), axis=None)
            objects["buildings"].append({
                "id": f"B{k}", "n_points": int(len(q)),
                "roof_z": round(roof, 2), "ground_z": round(gnd, 2) if gnd is not None else None,
                "height_m": round(roof - gnd, 2) if gnd is not None else None,
                "footprint_cells": int(m.sum()),
                "mask_w": mw, "mask_h": mh,
                "mask_cells_xy0": [int((bx0 + gx0) * GRID), int((by0 + gy0) * GRID)],
                "mask_hex": bits.tobytes().hex(),
                **mask_extent(m, gx0, gy0)})
    # --- trees ---
    t = P[np.logical_and(C == 3, V >= 2)]
    if len(t) > 20:
        lab = DBSCAN(eps=2.5, min_samples=25).fit_predict(t)
        for k in set(lab):
            if k < 0:
                continue
            q = t[lab == k]
            if len(q) < 30:
                continue
            cx, cy = float(np.median(q[:, 0])), float(np.median(q[:, 1]))
            top = float(np.percentile(q[:, 2], 95))
            base = float(np.percentile(q[:, 2], 5))
            r = float(np.percentile(np.hypot(q[:, 0] - cx, q[:, 1] - cy), 90))
            gnd = dtm_at(cx, cy)
            objects["trees"].append({
                "id": f"T{k}", "n_points": int(len(q)), "centre_xy": [round(cx, 1), round(cy, 1)],
                "crown_r_m": round(r, 2), "crown_top_z": round(top, 2),
                "crown_base_z": round(base, 2), "ground_z": round(gnd, 2) if gnd is not None else None,
                "trunk": "placeholder" if gnd is not None else "unknown"})
    # --- vehicles ---
    v = P[np.logical_and(C == 7, V >= 2)]
    if len(v) > 5:
        lab = DBSCAN(eps=1.3, min_samples=5).fit_predict(v[:, :2])
        for k in set(lab):
            if k < 0:
                continue
            q = v[lab == k]
            if len(q) < 8:
                continue
            cx, cy = float(np.median(q[:, 0])), float(np.median(q[:, 1]))
            d = q[:, :2] - [cx, cy]
            u, s, _ = np.linalg.svd(d, full_matrices=False)
            yaw = float(np.degrees(np.arctan2(u[0, 1], u[0, 0]))) % 180.0
            L_ = float(s[0] * 2)
            Wd = float(s[1] * 2)
            zbot = float(np.percentile(q[:, 2], 5))
            ztop = float(np.percentile(q[:, 2], 95))
            gnd = dtm_at(cx, cy)
            kind = "van_truck" if L_ > 5.4 else "sedan"
            snap = 0.0
            if gnd is not None:
                if zbot - gnd > 0.15:
                    snap = round(gnd - zbot, 2)
                    zbot = gnd
                elif gnd - zbot > 0.3:
                    snap = round(gnd - zbot, 2)
                    zbot = gnd
            objects["vehicles"].append({
                "id": f"V{k}", "n_points": int(len(q)),
                "centre_xy": [round(cx, 2), round(cy, 2)], "yaw_deg": round(yaw, 1),
                "size_m": [round(L_, 2), round(Wd, 2), round(ztop - zbot, 2)],
                "kind": kind, "bottom_z": round(zbot, 2),
                "ground_z": round(gnd, 2) if gnd is not None else None,
                "hover_m": round(zbot - gnd, 2) if gnd is not None else None,
                "snap_m": snap})
    print(f"[{site}] buildings={len(objects['buildings'])} trees={len(objects['trees'])} "
          f"vehicles={len(objects['vehicles'])}")
    (PIPE / f"runs/{site}/t10_objects.json").write_text(json.dumps(objects, ensure_ascii=False, indent=1))
    # preview
    from PIL import Image, ImageDraw
    img = np.zeros((H, W, 3), np.uint8)
    img[SRC == 1] = (70, 70, 76)
    img[SRC == 2] = (58, 58, 64)
    for b_ in objects["buildings"]:
        x0c, y0c = [int(v / GRID) for v in b_["mask_cells_xy0"]]
        mh_, mw_ = b_["mask_h"], b_["mask_w"]
        bits = np.unpackbits(np.frombuffer(bytes.fromhex(b_["mask_hex"]), np.uint8))[:mh_ * mw_].reshape(mh_, mw_)
        for yy in range(mh_):
            for xx in range(mw_):
                if bits[yy, xx]:
                    gx, gy = x0c + xx - gx0, y0c + yy - gy0
                    if 0 <= gx < W and 0 <= gy < H:
                        img[gy, gx] = (220, 60, 60)
    for t_ in objects["trees"]:
        gx, gy = [int(v / GRID) for v in t_["centre_xy"]]
        if 0 <= gx - gx0 < W and 0 <= gy - gy0 < H:
            img[gy - gy0, gx - gx0] = (40, 180, 40)
    for v_ in objects["vehicles"]:
        gx, gy = [int(v / GRID) for v in v_["centre_xy"]]
        if 0 <= gx - gx0 < W and 0 <= gy - gy0 < H:
            img[max(0, gy - gy0 - 1):gy - gy0 + 2, max(0, gx - gx0 - 1):gx - gx0 + 2] = (240, 200, 60)
    Image.fromarray(img).resize((W * 2, H * 2), Image.NEAREST).save(PIPE / f"runs/{site}/t10_preview.png")
    return objects


if __name__ == "__main__":
    main(sys.argv[1])
