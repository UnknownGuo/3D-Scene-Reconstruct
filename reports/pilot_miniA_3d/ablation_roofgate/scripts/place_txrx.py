#!/usr/bin/env python3
"""mini-A Tx/Rx 布点：显式候选点 + 硬约束校验（室外、离面 >=1.5 m、离建筑 >=2 m）。

候选点来自对 1 m 网格的扫描（见 probe_map.py 的输出）：南侧道路 y≈-6..-8，
北侧 y≈35..41，东侧 x≈239..246。每个角色给 3-5 个候选，按顺序取第一个通过校验的。
"""
import csv
import json
import os

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

REPO = "/home/guo/data/南航读博/19.code/3D-Scene-Construct"
R = f"{REPO}/reports/pilot_miniA_3d/ablation_roofgate"
PILOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/pilot_miniA_3d"
OBJ = f"{PILOT}/terra/MINIA/MINIA.obj"
NPZ = f"{R}/ablation_C2_D/miniA_04_mesh_attributes.npz"
OUT = f"{R}/gate4/rt_check"
MIN_CLEAR = 1.5
MIN_B = 2.0

ROLES = [
    ("Tx_high", 65.0, [(210, -4), (205, -6), (215, -3), (210, 36)]),
    ("Tx_mid", 18.0, [(215, -5), (205, -4.5), (212, -6), (208, 30)]),
    ("Rx_LoS_1", 1.5, [(195, -6.5), (195, -5.5), (200, -7), (190, -7)]),
    ("Rx_LoS_2", 1.5, [(215, -7.5), (215, -6.5), (210, -8), (220, -7)]),
    ("Rx_LoS_3", 1.5, [(235, -6.5), (232, -7.5), (238, -6), (228, -8)]),
    ("Rx_NLoS_1", 1.5, [(200, 36), (196, 37), (204, 35), (198, 39)]),
    ("Rx_NLoS_2", 1.5, [(225, 37), (222, 38), (228, 36), (226, 40)]),
    ("Rx_NLoS_3", 1.5, [(241, 8), (242, 20), (243, 14), (241, 24)]),
    ("Rx_low_15", 15.0, [(212, 36), (208, 37), (216, 36)]),
    ("Rx_low_30", 30.0, [(212, 36), (208, 37), (216, 36)]),
]


def lean(path):
    V, F = [], []
    for line in open(path, errors="ignore"):
        if line[:2] == "v ":
            a = line.split(); V.append((float(a[1]), float(a[2]), float(a[3])))
        elif line[:2] == "f ":
            a = line.split()
            F.append((int(a[1].split("/")[0]) - 1, int(a[2].split("/")[0]) - 1, int(a[3].split("/")[0]) - 1))
    return np.asarray(V, np.float64), np.asarray(F, np.int64)


def local_ground(fc, cell=2.0, radius_m=25.0):
    x0, y0 = float(fc[:, 0].min()), float(fc[:, 1].min())
    nx = int(np.ceil((fc[:, 0].max() - x0) / cell)) + 1
    ny = int(np.ceil((fc[:, 1].max() - y0) / cell)) + 1
    ix = np.clip(((fc[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((fc[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    g = np.full((nx, ny), np.inf)
    np.minimum.at(g, (ix, iy), fc[:, 2])
    for _ in range(4000):
        inv = ~np.isfinite(g)
        if not inv.any():
            break
        acc = np.zeros_like(g); cnt = np.zeros_like(g)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                sh = np.roll(np.roll(g, dx, 0), dy, 1)
                ok = np.isfinite(sh)
                acc[ok] += sh[ok]; cnt[ok] += 1
        upd = inv & (cnt > 0)
        if not upd.any():
            break
        g[upd] = acc[upd] / cnt[upd]
    st = np.stack([np.roll(np.roll(g, dx, 0), dy, 1) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    g = np.median(st, axis=0)
    r = max(1, int(round(radius_m / cell)))
    pad = np.pad(g, r, mode="edge")
    out = np.full_like(g, np.inf)
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            out = np.minimum(out, pad[r + dx:r + dx + nx, r + dy:r + dy + ny])
    return out[ix, iy]


def pt_tri_dist(p, tri):
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab = b - a; ac = c - a; ap = p - a
    d1 = np.einsum("ij,ij->i", ab, ap); d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp); d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp); d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    v = vb / denom; w = vc / denom
    res = a + ab * v[:, None] + ac * w[:, None]
    m = (d1 <= 0) & (d2 <= 0); res[m] = a[m]
    m = (d3 >= 0) & (d4 <= d3); res[m] = b[m]
    m = (d6 >= 0) & (d5 <= d6); res[m] = c[m]
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = d1 / np.where((d1 - d3) == 0, 1e-12, d1 - d3); res[m] = (a + ab * t[:, None])[m]
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    t = (d4 - d3) / np.where(((d4 - d3) + (d5 - d6)) == 0, 1e-12, (d4 - d3) + (d5 - d6))
    res[m] = (b + (c - b) * t[:, None])[m]
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = d2 / np.where((d2 - d6) == 0, 1e-12, d2 - d6); res[m] = (a + ac * t[:, None])[m]
    return np.linalg.norm(res - p, axis=1)


def main():
    os.makedirs(OUT, exist_ok=True)
    V, F = lean(OBJ)
    tri = V[F]
    cen = tri.mean(1)
    tree = cKDTree(cen)
    g = local_ground(cen)
    lab = np.load(NPZ)["label_id"].astype(int)

    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1)[:, None], 1e-12)
    horiz = np.abs(fn[:, 2]) > 0.8

    b = (lab == 1) & (cen[:, 2] > g + 40)
    bx0, bx1 = float(cen[b, 0].min()), float(cen[b, 0].max())
    by0, by1 = float(cen[b, 1].min()), float(cen[b, 1].max())

    gx0, gy0 = float(cen[:, 0].min()), float(cen[:, 1].min())
    G = 1.0
    nX = int(np.ceil((cen[:, 0].max() - gx0) / G)) + 1
    nY = int(np.ceil((cen[:, 1].max() - gy0) / G)) + 1
    occ = np.zeros((nX, nY), bool)
    bb = ((lab == 1) & (cen[:, 2] > g + 3)
          & (cen[:, 0] > bx0 - 1.5) & (cen[:, 0] < bx1 + 1.5)
          & (cen[:, 1] > by0 - 1.5) & (cen[:, 1] < by1 + 1.5))
    occ[np.clip(((cen[bb, 0] - gx0) / G).astype(int), 0, nX - 1),
        np.clip(((cen[bb, 1] - gy0) / G).astype(int), 0, nY - 1)] = True
    d2b = distance_transform_edt(~occ) * G

    def bdist(x, y):
        return float(d2b[int(np.clip((x - gx0) / G, 0, nX - 1)),
                         int(np.clip((y - gy0) / G, 0, nY - 1))])

    ltree = cKDTree(cen[:, :2])

    def ground_at(x, y):
        idx = ltree.query_ball_point([x, y], 1.2)
        if not idx:
            return float(cen[ltree.query([x, y])[1], 2])
        idx = np.array(idx)
        h = idx[horiz[idx]]
        return float(np.max(cen[h, 2])) if len(h) else float(np.min(cen[idx, 2]))

    def terrain_at(x, y):
        """地形地面：3 m 邻域内水平面的最低 z（排除树冠/绿篱顶部）。"""
        idx = ltree.query_ball_point([x, y], 3.0)
        if not idx:
            return float(cen[ltree.query([x, y])[1], 2])
        idx = np.array(idx)
        h = idx[horiz[idx]]
        return float(np.min(cen[h, 2])) if len(h) else float(np.min(cen[idx, 2]))

    def clearance(p):
        idx = tree.query_ball_point(p, 4.0)
        if not idx:
            return 99.0
        return float(np.min(pt_tri_dist(p, tri[idx])))

    pts = []
    for name, zoff, opts in ROLES:
        got = None
        for (x0, y0) in opts:
            for dx in (0, 1, -1):
                for dy in (0, 1, -1):
                    x, y = x0 + dx, y0 + dy
                    z = round((terrain_at(x, y) if zoff > 5 else ground_at(x, y)) + zoff, 2)
                    c = clearance(np.array([x, y, z]))
                    db = bdist(x, y)
                    if c >= MIN_CLEAR - 1e-6 and db >= MIN_B:
                        got = (x, y, z, c, db); break
                if got:
                    break
            if got:
                break
        if not got:
            for (x0, y0) in opts:
                z = round(ground_at(x0, y0) + zoff, 2)
                print(f"      [dbg] {name} ({x0},{y0}) z={z} c={clearance(np.array([x0, y0, z])):.2f} db={bdist(x0, y0):.1f}")
            raise RuntimeError(f"{name}: 候选点全部不满足约束")
        x, y, z, c, db = got
        print(f"  {name:10s} x={x:7.2f} y={y:7.2f} z={z:7.2f} "
              f"(terrain{z - terrain_at(x, y):+6.1f} m) clear={c:5.2f} d_build={db:4.1f}")
        pts.append(dict(name=name, x=round(x, 2), y=round(y, 2), z=round(z, 2),
                        z_rel_terrain=round(z - terrain_at(x, y), 2),
                        z_rel_surface=round(z - ground_at(x, y), 2),
                        clearance_m=round(c, 2), dist_to_building_m=round(db, 1)))

    json.dump(dict(footprint=[bx0, bx1, by0, by1], min_clearance_m=MIN_CLEAR, points=pts),
              open(f"{OUT}/points.json", "w"), ensure_ascii=False, indent=2)
    with open(f"{OUT}/points.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pts[0].keys())); w.writeheader(); w.writerows(pts)

    sub = np.random.default_rng(0).choice(len(cen), size=min(50000, len(cen)), replace=False)
    fig = plt.figure(figsize=(16, 7))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.scatter(cen[sub, 0], cen[sub, 1], s=0.3, c="0.78", linewidths=0)
    ax1.scatter(cen[b, 0][::4], cen[b, 1][::4], s=0.4, c="k")
    for p in pts:
        tx = p["name"].startswith("Tx")
        ax1.scatter(p["x"], p["y"], s=90 if tx else 60, c="#d62728" if tx else "#1f77b4",
                    marker="^" if tx else "o", edgecolors="k", zorder=5)
        ax1.annotate(p["name"], (p["x"], p["y"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax1.set_aspect("equal"); ax1.set_xlabel("x [m]"); ax1.set_ylabel("y [m]")
    ax1.set_title("top view · black = building faces · red Tx, blue Rx")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.scatter(cen[sub, 0], cen[sub, 1], cen[sub, 2], s=0.25, c=cen[sub, 2], cmap="Greys", alpha=.35)
    for p in pts:
        tx = p["name"].startswith("Tx")
        ax2.scatter([p["x"]], [p["y"]], [p["z"]], s=45, c="#d62728" if tx else "#1f77b4",
                    marker="^" if tx else "o")
        ax2.text(p["x"], p["y"], p["z"] + 2, p["name"], fontsize=7)
    ax2.view_init(elev=20, azim=-115)
    ax2.set_xlabel("x"); ax2.set_ylabel("y"); ax2.set_zlabel("z")
    ax2.set_title("oblique view")
    fig.tight_layout()
    fig.savefig(f"{OUT}/layout.png", dpi=150)
    print("wrote", f"{OUT}/layout.png")


if __name__ == "__main__":
    main()
