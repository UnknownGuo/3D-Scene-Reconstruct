#!/usr/bin/env python3
"""Extract per-building footprints + heights from the full-A semantic mesh.

Output: buildings.json (world XY polygons, base z, height) + a top-view PNG.
"""
import json
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

sys.path.insert(0, "/home/guo/data/南航读博/19.code/3D-Scene-Construct/reports/fullA_c2d/scripts")
import fullA_export as X  # noqa: E402

NPZ = sys.argv[1]
OUT = sys.argv[2]
CELL = 0.5
MIN_AREA = 30.0

blocks, V, F = X.load_region("A")
lab = np.load(NPZ)["label_id"].astype(np.int32)
fc = V[F].mean(1).astype(np.float64)
g = X.local_ground(fc)

BID = 1
fn_all = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
nz_all = np.abs(fn_all[:, 2] / np.maximum(np.linalg.norm(fn_all, axis=1), 1e-12))
# 用屋面（近水平）做实例分割：每栋楼的屋顶是连通面，立面是稀疏带孔的点阵
m = (lab == BID) & (fc[:, 2] > g + 2.5) & (nz_all > 0.65)
print("roof faces", int(m.sum()), flush=True)
P = fc[m]
zrel = P[:, 2] - g[m]

x0, y0 = float(P[:, 0].min()) - 2, float(P[:, 1].min()) - 2
x1, y1 = float(P[:, 0].max()) + 2, float(P[:, 1].max()) + 2
nx = int(np.ceil((x1 - x0) / CELL))
ny = int(np.ceil((y1 - y0) / CELL))
occ = np.zeros((nx, ny), bool)
occ[np.clip(((P[:, 0] - x0) / CELL).astype(int), 0, nx - 1),
    np.clip(((P[:, 1] - y0) / CELL).astype(int), 0, ny - 1)] = True
# 先腐蚀 2 格（1 m）断开围墙/栏杆造成的细桥，再标注，最后把腐蚀掉的格子归给最近标签
occ = ndimage.binary_closing(occ, np.ones((3, 3)), iterations=2)
occ = ndimage.binary_fill_holes(occ)
lab2, n = ndimage.label(occ, structure=np.ones((3, 3)))
print("components", n, flush=True)
ix_all = np.clip(((P[:, 0] - x0) / CELL).astype(int), 0, nx - 1)
iy_all = np.clip(((P[:, 1] - y0) / CELL).astype(int), 0, ny - 1)
cid_of_pt = lab2[ix_all, iy_all]

sizes = ndimage.sum(occ, lab2, range(1, n + 1))
area_cell = CELL * CELL


def min_area_rect(pts):
    """最小面积外接矩形（凸包 + 旋转卡壳的暴力角度扫描）。"""
    if len(pts) < 3:
        return None
    hull = ConvexHull(pts)
    hp = pts[hull.vertices]
    best = None
    for i in range(len(hp)):
        ang = np.arctan2(*(hp[(i + 1) % len(hp)] - hp[i])[::-1])
        c, s = np.cos(-ang), np.sin(-ang)
        R = np.array([[c, -s], [s, c]])
        q = hp @ R.T
        w = q[:, 0].max() - q[:, 0].min()
        h = q[:, 1].max() - q[:, 1].min()
        a = w * h
        if best is None or a < best[0]:
            best = (a, ang, w, h, q[:, 0].min(), q[:, 1].min())
    a, ang, w, h, qx, qy = best
    corners = np.array([[qx, qy], [qx + w, qy], [qx + w, qy + h], [qx, qy + h]])
    c, s = np.cos(ang), np.sin(ang)
    return corners @ np.array([[c, s], [-s, c]])


def rdp(pts, eps):
    """Ramer-Douglas-Peucker 折线简化（闭合多边形近似）。"""
    if len(pts) < 4:
        return pts
    keep = [0, len(pts) - 1]
    def rec(i, j):
        if j <= i + 1:
            return
        p0, p1 = pts[i], pts[j]
        d = p1 - p0
        L = np.linalg.norm(d)
        if L < 1e-9:
            return
        n = np.array([-d[1], d[0]]) / L
        dist = np.abs((pts[i + 1:j] - p0) @ n)
        k = int(np.argmax(dist))
        if dist[k] > eps:
            keep.append(i + 1 + k)
            rec(i, i + 1 + k)
            rec(i + 1 + k, j)
    rec(0, len(pts) - 1)
    return pts[sorted(set(keep))]


def polygon_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def split_component(sel, target_area_cells):
    """对过大的连通域做"腐蚀到分叉再长回"的拆分；返回若干子掩膜。"""
    sub = sel
    for _ in range(14):
        er = ndimage.binary_erosion(sub, np.ones((3, 3)))
        if not er.any():
            break
        lb, k = ndimage.label(er, structure=np.ones((3, 3)))
        if k >= 2:
            idx = ndimage.distance_transform_edt(lb == 0, return_distances=False, return_indices=True)
            full = lb[idx[0], idx[1]]
            out = []
            for kk in range(1, k + 1):
                m = (full == kk) & sel
                if m.sum() >= target_area_cells * 0.25:
                    out.append(m)
            if len(out) >= 2:
                merged = []
                for m in out:
                    merged.extend(split_component(m, target_area_cells) if m.sum() > target_area_cells else [m])
                return merged
            return [sel]
        sub = er
    return [sel]


buildings = []
MAX_CELLS = int(2500 / (CELL * CELL))
for cid in range(1, n + 1):
    a = sizes[cid - 1] * area_cell
    if a < MIN_AREA:
        continue
    sel_full = lab2 == cid
    pieces = split_component(sel_full, MAX_CELLS) if sel_full.sum() > MAX_CELLS else [sel_full]
    for piece in pieces:
        a = float(piece.sum()) * area_cell
        if a < MIN_AREA:
            continue
        xs, ys = np.where(piece)
        px = x0 + (xs + 0.5) * CELL
        py = y0 + (ys + 0.5) * CELL
        pts = np.stack([px, py], 1)
        rect = min_area_rect(pts)
        fill = a / max(polygon_area(rect), 1e-9)
        poly = rect
        sel_pt = piece[ix_all, iy_all]
        zs = P[sel_pt, 2] if sel_pt.any() else P[:, 2]
        base = float(np.percentile(zs, 2))
        top = float(np.percentile(zs, 98))
        buildings.append(dict(
            id=len(buildings), poly=[[round(float(u), 2), round(float(v), 2)] for u, v in poly],
            area_m2=round(float(a), 1), rect_fill=round(float(fill), 3),
            base_z=round(base, 2), top_z=round(top, 2), height=round(top - base, 2),
            kind="rect" if fill >= 0.45 else "poly"))

buildings.sort(key=lambda b: -b["area_m2"])
for i, b in enumerate(buildings):
    b["id"] = i
json.dump(dict(cell=CELL, bbox=[x0, y0, x1, y1], buildings=buildings),
          open(OUT, "w"), ensure_ascii=False, indent=1)
print("buildings", len(buildings), "total area", round(sum(b["area_m2"] for b in buildings), 1))
hs = np.array([b["height"] for b in buildings])
print("height p10/50/90", np.round(np.percentile(hs, [10, 50, 90]), 1))
print("tall(>30m)", int((hs > 30).sum()), "low(<10m)", int((hs < 10).sum()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(10, 14))
ax.set_aspect("equal")
for b in buildings:
    p = np.array(b["poly"])
    ax.fill(p[:, 0], p[:, 1], alpha=0.6,
            color="#c44" if b["height"] > 30 else ("#48a" if b["height"] > 12 else "#7a7"))
ax.set_xlim(x0, x1)
ax.set_ylim(y0, y1)
ax.set_title(f"{len(buildings)} buildings (red>30m, blue>12m, green<12m)")
fig.tight_layout()
fig.savefig(OUT.replace(".json", "_top.png"), dpi=110)
print("wrote", OUT)
