#!/usr/bin/env python3
"""Ground class raster + tree/car instances for the A region."""
import json
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, "/home/guo/data/南航读博/19.code/3D-Scene-Construct/reports/fullA_c2d/scripts")
import fullA_export as X  # noqa: E402

NPZ = sys.argv[1]
OUTDIR = sys.argv[2]
CELL = 0.5

blocks, V, F = X.load_region("A")
lab = np.load(NPZ)["label_id"].astype(np.int32)
fc = V[F].mean(1).astype(np.float64)
g = X.local_ground(fc)
x0 = float(fc[:, 0].min()) - 2
y0 = float(fc[:, 1].min()) - 2
x1 = float(fc[:, 0].max()) + 2
y1 = float(fc[:, 1].max()) + 2
nx = int(np.ceil((x1 - x0) / CELL))
ny = int(np.ceil((y1 - y0) / CELL))
ix = np.clip(((fc[:, 0] - x0) / CELL).astype(int), 0, nx - 1)
iy = np.clip(((fc[:, 1] - y0) / CELL).astype(int), 0, ny - 1)

# 地面类：只取低处面（zrel<6）避免屋顶被投到地面
low = (fc[:, 2] - g) < 6.0
cls = np.zeros((nx, ny), np.int16)
hit = np.zeros((nx, ny), bool)
zmap = np.full((nx, ny), np.nan, np.float32)
order = np.argsort(fc[:, 2])
for i in order:
    if not low[i]:
        continue
    a, b = ix[i], iy[i]
    if not hit[a, b]:
        hit[a, b] = True
        cls[a, b] = lab[i]
        zmap[a, b] = fc[i, 2]
# 填洞：最近邻
if (~hit).any():
    idx = ndimage.distance_transform_edt(~hit, return_distances=False, return_indices=True)
    cls = cls[idx[0], idx[1]]
    zmap = zmap[idx[0], idx[1]]
np.savez_compressed(f"{OUTDIR}/ground.npz", cls=cls, z=zmap, x0=x0, y0=y0, cell=CELL,
                    nx=nx, ny=ny)

# 树：树冠面聚类
tm = (lab == 7) & ((fc[:, 2] - g) > 2.0)
tp = fc[tm]
print("tree faces", len(tp), flush=True)
tree = cKDTree(tp[:, :2])
seen = np.zeros(len(tp), bool)
trees = []
for i in range(len(tp)):
    if seen[i]:
        continue
    nb = tree.query_ball_point(tp[i, :2], 3.4)
    nb = [j for j in nb if not seen[j]]
    if len(nb) < 24:
        seen[i] = True
        continue
    p = tp[nb]
    seen[nb] = True
    h = float(np.percentile(p[:, 2], 95) - np.percentile(p[:, 2], 5))
    trees.append(dict(x=round(float(p[:, 0].mean()), 2), y=round(float(p[:, 1].mean()), 2),
                      z=round(float(np.percentile(p[:, 2], 5)), 2),
                      r=round(float(np.clip(np.sqrt(len(nb)) * 0.35, 1.2, 4.5)), 2),
                      h=round(float(np.clip(max(h, 3.0), 4.0, 14.0)), 2)))

# 车：车身面聚类
cm = lab == 13
cp = fc[cm]
print("car faces", len(cp), flush=True)
cars = []
if len(cp):
    ct = cKDTree(cp[:, :2])
    seen = np.zeros(len(cp), bool)
    for i in range(len(cp)):
        if seen[i]:
            continue
        nb = ct.query_ball_point(cp[i, :2], 1.6)
        nb = [j for j in nb if not seen[j]]
        seen[nb] = True
        if len(nb) < 12:
            continue
        p = cp[nb]
        L = float(np.ptp(p[:, 0])); W = float(np.ptp(p[:, 1]))
        if not (2.5 < max(L, W) < 7.0 and 1.2 < min(L, W) < 3.2):
            continue
        cars.append(dict(x=round(float(p[:, 0].mean()), 2), y=round(float(p[:, 1].mean()), 2),
                         z=round(float(np.percentile(p[:, 2], 5)), 2),
                         L=round(max(L, W), 2), W=round(min(L, W), 2),
                         heading=0.0 if L >= W else 90.0))
    print("cars", len(cars))

json.dump(dict(trees=trees, cars=cars), open(f"{OUTDIR}/vegetation.json", "w"), ensure_ascii=False)
print("trees", len(trees), "cars", len(cars))
print("DONE")
