"""Facade texture harvesting v2: partial-warp + visibility-mask compositing.

The 45-degree oblique flight almost never contains a whole facade in one frame,
so instead of requiring 4 corners in-frame we warp every candidate view into
facade space, keep only the pixels that actually came from inside the image,
and blend them with weight = cos(incidence) * pixel-per-metre.
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
PHOTO = "/home/guo/data3/mea_0910_data/丽水/1_原始数据/无人机照片_小区"
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/facade_tex2"
LO, HI = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 10**9)

CELL = 512
MAX_DIST = 260.0
MIN_COS = 0.35
MAX_VIEWS = 10

os.makedirs(OUT, exist_ok=True)

B = json.load(open(f"{ROOT}/fullA_build/buildings_split.json"))["buildings"]
poses = json.load(open(f"{ROOT}/gate3/poses_local.json"))


def clamp_b(bid):
    return bid


idx = {}
for r, d, fs in os.walk(PHOTO):
    for f in fs:
        if f.lower().endswith(".jpg"):
            idx[f] = os.path.join(r, f)

FR = []
for key in ("A", "B"):
    if key not in poses:
        continue
    v = poses[key]
    K = v["K"]
    wh = v["wh"]
    for fn, fr in v["frames"].items():
        FR.append((fn, np.array(fr["R_wc"], float), np.array(fr["C"], float),
                   K[0], K[1], K[2], K[3], wh[0], wh[1]))
print("frames", len(FR), flush=True)

cache = {}


def load(fn):
    if fn in cache:
        return cache[fn]
    p = idx.get(fn)
    im = cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_4) if p else None
    cache[fn] = im
    if len(cache) > 60:
        cache.pop(next(iter(cache)))
    return im


def side_texture(p, q, z0, z1, nout):
    span = float(np.linalg.norm(q - p))
    hh = max(z1 - z0, 1.0)
    W = CELL
    Hh = max(64, min(int(round(CELL * hh / max(span, 1e-6))), CELL * 2))
    inset = 0.06 * (z1 - z0)
    X = np.array([[p[0], p[1], z0 + inset], [q[0], q[1], z0 + inset],
                  [q[0], q[1], z1 - inset], [p[0], p[1], z1 - inset]], float)
    mid = np.array([(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (z0 + z1) / 2])
    dst = np.array([[0, Hh], [W, Hh], [W, 0], [0, 0]], np.float32)
    stack = []
    used = 0
    for (fn, R, C, fx, fy, cx, cy, iw, ih) in FR:
        d = C - mid
        dist = float(np.linalg.norm(d))
        if dist < 6 or dist > MAX_DIST:
            continue
        cosv = float(np.dot(nout, d[:2]) / max(dist, 1e-6))
        if cosv < MIN_COS:
            continue
        P = X - C
        pc = P @ R.T
        if (pc[:, 2] < 2).any():
            continue
        u = fx * pc[:, 0] / pc[:, 2] + cx
        vv = fy * pc[:, 1] / pc[:, 2] + cy
        # 缩放后的图像坐标
        su, sv = u / 4.0, vv / 4.0
        iw4, ih4 = iw / 4.0, ih / 4.0
        if su.max() < 0 or su.min() > iw4 or sv.max() < 0 or sv.min() > ih4:
            continue
        # 投影四边形的屏幕面积（判断是否退化）
        xs, ys = su, sv
        a = 0.5 * abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))
        if a < 60:
            continue
        src = np.stack([su, sv], 1).astype(np.float32)
        try:
            Mx = cv2.getPerspectiveTransform(src, dst)
        except cv2.error:
            continue
        img = load(fn)
        if img is None:
            continue
        warped = cv2.warpPerspective(img, Mx, (W, Hh), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        ones = np.full((img.shape[0], img.shape[1]), 255, np.uint8)
        mask = cv2.warpPerspective(ones, Mx, (W, Hh), flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        m = (mask > 0).astype(np.float32)
        ppm = abs(u[1] - u[0]) / max(span, 1e-6)
        w = cosv * min(ppm, 50.0) / 50.0
        stack.append((warped.astype(np.float32), m, w))
        used += 1
        if used >= MAX_VIEWS:
            break
    if used == 0:
        return None, 0, 0.0
    # 逐像素中值（遮挡物是少数时会被剔除）
    acc = np.stack([s_[0] for s_ in stack]).astype(np.float32)
    msk = np.stack([s_[1] for s_ in stack])
    acc[msk <= 0] = np.nan
    med = np.nanmedian(acc, axis=0)
    cov = float(np.isfinite(med[..., 0]).mean())
    good = float(np.isfinite(acc[..., 0]).sum(0).mean())
    out = np.where(np.isfinite(med), med, 128.0)
    return np.clip(out, 0, 255).astype(np.uint8), used, cov


index = []
for bd in B:
    if not (LO <= bd["id"] <= HI):
        continue
    poly = np.array(bd["poly"], float)
    if len(poly) < 3:
        continue
    z0 = bd["base_z"]
    z1 = z0 + max(bd["height"], 2.5)
    ctr = poly.mean(0)
    atlas = np.full((CELL * 2, CELL * 2, 3), 148, np.uint8)
    cells = {}
    for si in range(min(4, len(poly))):
        p, q = poly[si], poly[(si + 1) % len(poly)]
        d = q - p
        L = float(np.linalg.norm(d))
        if L < 1.0:
            continue
        uu = d / L
        nout = np.array([uu[1], -uu[0]])
        mid2 = (p + q) / 2
        if np.dot(nout, mid2 - ctr) < 0:
            nout = -nout
        tex, n, cov = side_texture(p, q, z0, z1, nout)
        cy, cx = (si // 2) * CELL, (si % 2) * CELL
        if tex is not None:
            atlas[cy:cy + CELL, cx:cx + CELL] = cv2.resize(tex, (CELL, CELL), interpolation=cv2.INTER_AREA)
        cells[si] = dict(views=n, coverage=round(cov, 3))
        print(f"b{bd['id']:03d} side{si} views={n} cov={cov:.2f}", flush=True)
    fn = f"b{bd['id']:03d}.jpg"
    cv2.imwrite(os.path.join(OUT, fn), atlas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    index.append(dict(id=bd["id"], atlas=fn, cells=cells,
                      rect=[float(poly[:, 0].min()), float(poly[:, 1].min()),
                            float(poly[:, 0].max()), float(poly[:, 1].max())]))
    print("wrote", fn, flush=True)

json.dump(index, open(os.path.join(OUT, "index.json"), "w"), indent=1)
print("FACADE2_OK", len(index))
