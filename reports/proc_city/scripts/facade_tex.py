"""Facade texture harvesting: project aerial photos onto building facades.

Runs on lab. For each building (rect footprint) and each of its 4 sides, pick the
best-seeing photos, warp the facade plane to a rectangle, and take the per-pixel
median. Writes one 2x2 atlas per building (512 px per side) + index.json.
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
PHOTO = "/home/guo/data3/mea_0910_data/丽水/1_原始数据/无人机照片_小区"
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/facade_tex"
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0
CELL = 512
TOPK = 5
MIN_COS = 0.25
MAX_DIST = 320.0

os.makedirs(OUT, exist_ok=True)

B = json.load(open(f"{ROOT}/fullA_build/buildings_split.json"))["buildings"]
if LIMIT:
    B = B[:LIMIT]

poses = json.load(open(f"{ROOT}/gate3/poses_local.json"))
frames, Ks = {}, {}
for key in ("A", "B"):
    if key not in poses:
        continue
    v = poses[key]
    Ks[key] = (v["K"], v["wh"])
    for fn, fr in v["frames"].items():
        frames[fn] = (np.array(fr["R_wc"], float), np.array(fr["C"], float), key)
print("frames", len(frames), flush=True)

# 建文件名索引（一次 walk）
idx = {}
for r, d, fs in os.walk(PHOTO):
    for f in fs:
        if f.lower().endswith(".jpg"):
            idx[f] = os.path.join(r, f)
print("photos indexed", len(idx), flush=True)


def proj(R, C, K, X):
    Xc = (X - C) @ R.T          # world -> camera
    z = Xc[:, 2]
    u = K[0] * Xc[:, 0] / z + K[2]
    v = K[1] * Xc[:, 1] / z + K[3]
    return np.stack([u, v], 1), z


def side_candidates(p, q, z0, z1, nout, mid):
    cands = []
    for fn, (R, C, key) in frames.items():
        d = C - mid
        dist = float(np.linalg.norm(d))
        if dist < 8 or dist > MAX_DIST:
            continue
        cosv = float(np.dot(nout, d[:2]) / max(dist, 1e-6))
        if cosv < MIN_COS:
            continue
        K, wh = Ks[key]
        X = np.array([[p[0], p[1], z0], [q[0], q[1], z0], [q[0], q[1], z1], [p[0], p[1], z1]], float)
        uv, z = proj(R, C, K, X)
        if (z <= 1.0).any():
            continue
        W, H = wh
        if (uv[:, 0] < 30).any() or (uv[:, 0] > W - 30).any():
            continue
        if (uv[:, 1] < 30).any() or (uv[:, 1] > H - 30).any():
            continue
        area = 0.5 * abs(np.dot(uv[1] - uv[0], uv[3] - uv[0]) - np.dot(uv[2] - uv[0], uv[3] - uv[1]))
        if area < 4000:
            continue
        # 分辨率：像素/米
        span = float(np.linalg.norm(q - p))
        ppm = abs(uv[1][0] - uv[0][0]) / max(span, 1e-6)
        score = cosv * min(ppm, 60.0) * (1.0 if dist < 200 else 0.7)
        cands.append((score, fn, uv, cosv, ppm))
    cands.sort(key=lambda t: -t[0])
    return cands[:TOPK]


def harvest(p, q, z0, z1, nout, mid):
    cands = side_candidates(p, q, z0, z1, nout, mid)
    if not cands:
        return None, 0
    acc = []
    for score, fn, uv, cosv, ppm in cands:
        path = idx.get(fn)
        if not path:
            continue
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        # 目标矩形：宽高按真实比例
        span = float(np.linalg.norm(q - p))
        hh = z1 - z0
        W = CELL
        Hh = int(round(CELL * hh / max(span, 1e-6)))
        Hh = max(64, min(Hh, CELL * 2))
        src = uv.astype(np.float32)
        dst = np.array([[0, Hh], [W, Hh], [W, 0], [0, 0]], np.float32)
        Mx = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(img, Mx, (W, Hh), flags=cv2.INTER_AREA,
                                  borderMode=cv2.BORDER_REFLECT)
        out = cv2.resize(out, (CELL, CELL), interpolation=cv2.INTER_AREA)
        acc.append(out.astype(np.float32))
    if not acc:
        return None, 0
    med = np.median(np.stack(acc), axis=0).astype(np.uint8)
    return med, len(acc)


index = []
for bi, bd in enumerate(B):
    poly = np.array(bd["poly"], float)
    if len(poly) < 3:
        continue
    z0 = bd["base_z"]
    z1 = z0 + max(bd["height"], 2.5)
    ctr = poly.mean(0)
    ctr3 = np.array([ctr[0], ctr[1], (z0 + z1) / 2])
    atlas = np.full((CELL * 2, CELL * 2, 3), 200, np.uint8)
    cells = {}
    for si in range(min(4, len(poly))):
        p, q = poly[si], poly[(si + 1) % len(poly)]
        d = q - p
        L = float(np.linalg.norm(d))
        if L < 1.0:
            continue
        u = d / L
        nout = np.array([u[1], -u[0]])
        mid = np.array([(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (z0 + z1) / 2])
        if np.dot(nout, mid[:2] - ctr) < 0:
            nout = -nout
        tex, n = harvest(p, q, z0, z1, nout, mid)
        cy, cx = (si // 2) * CELL, (si % 2) * CELL
        if tex is not None:
            atlas[cy:cy + CELL, cx:cx + CELL] = tex
        else:
            atlas[cy:cy + CELL, cx:cx + CELL] = (90, 92, 96)
        cells[si] = dict(ok=n > 0, views=n)
        print(f"  b{bd['id']} side{si} views={n}", flush=True)
    fn = f"b{bd['id']:03d}.jpg"
    cv2.imwrite(os.path.join(OUT, fn), atlas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    index.append(dict(id=bd["id"], atlas=fn, cells=cells,
                      rect=[float(poly[:, 0].min()), float(poly[:, 1].min()),
                            float(poly[:, 0].max()), float(poly[:, 1].max())]))
    print("wrote", fn, flush=True)

json.dump(index, open(os.path.join(OUT, "index.json"), "w"), indent=1)
print("FACADE_OK", len(index))
