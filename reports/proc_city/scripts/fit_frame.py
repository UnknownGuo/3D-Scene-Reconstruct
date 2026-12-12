"""Fit the 2D similarity between the scene frame and a drone-photo pose frame.

Objective: mean image-gradient magnitude sampled inside the projected building
footprints (buildings are textured, roads/vegetation are smooth). Search over
scale, rotation (including the reflection ambiguity) and translation.
"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

POSE, PHOTO, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(POSE))
B = json.load(open("buildings_split.json"))["buildings"]
K = d["K"]["A"]
fx, fy, cx, cy = K[0], K[1], K[2], K[3]
W, H = 8192, 5460

img = Image.open(PHOTO).convert("L")
imw, imh = img.size
a = np.asarray(img, float)
gx = np.abs(np.diff(a, axis=1))[:-1, :]
gy = np.abs(np.diff(a, axis=0))[:, :-1]
grad = np.zeros_like(a)
grad[:-1, :-1] = np.hypot(gx, gy)
grad /= (np.percentile(grad, 99) + 1e-9)

# 每个建筑采样 25 个内部点（世界坐标，含高度中值）
pts, zs = [], []
for b in B:
    p = np.array(b["poly"], float)
    lo, hi = p.min(0), p.max(0)
    for u in np.linspace(0.15, 0.85, 5):
        for v in np.linspace(0.15, 0.85, 5):
            pts.append([lo[0] + u * (hi[0] - lo[0]), lo[1] + v * (hi[1] - lo[1])])
            zs.append(b["base_z"] + 0.5 * b["height"])
pts = np.array(pts)
zs = np.array(zs)
P3 = np.column_stack([pts, zs])
print("sample points", len(pts), flush=True)


def score(theta_deg, s, tx, ty, refl, fr):
    R = np.array(fr["R"], float)
    C = np.array(fr["C"], float)
    th = np.radians(theta_deg)
    M = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    q = pts.copy()
    if refl:
        q[:, 1] = -q[:, 1]
    q = (M @ (q * s).T).T + np.array([tx, ty])
    X = np.column_stack([q, zs])
    pc = (X - C) @ R.T
    ok = pc[:, 2] > 2.0
    if ok.sum() < 200:
        return -1.0
    u = fx * pc[ok, 0] / pc[ok, 2] + cx
    v = fy * pc[ok, 1] / pc[ok, 2] + cy
    su, sv = u * imw / W, v * imh / H
    inb = (su >= 0) & (su < imw - 1) & (sv >= 0) & (sv < imh - 1)
    if inb.sum() < 200:
        return -1.0
    vals = grad[sv[inb].astype(int), su[inb].astype(int)]
    return float(vals.mean()) * (0.3 + 0.7 * inb.mean())


fr = d["frames"][1]
best = None
for refl in (False, True):
    for theta in range(0, 360, 15):
        for s in (0.7, 0.85, 1.0, 1.2, 1.45):
            v = score(theta, s, 0.0, 0.0, refl, fr)
            if best is None or v > best[0]:
                best = (v, theta, s, 0.0, 0.0, refl)
print("coarse best", best, flush=True)

# 局部细化
v0, th0, s0, tx0, ty0, rf = best
cur = (v0, th0, s0, tx0, ty0)
for step in (12, 4, 1, 0.3):
    improved = True
    while improved:
        improved = False
        for dth in (-step, step):
            for ds in (1 - step * 0.01, 1 + step * 0.01):
                for dtx in (-step * 2, step * 2):
                    for dty in (-step * 2, step * 2):
                        cand = (cur[1] + dth, cur[2] * ds, cur[3] + dtx, cur[4] + dty)
                        v = score(cand[0], cand[1], cand[2], cand[3], rf, fr)
                        if v > cur[0]:
                            cur = (v, *cand)
                            improved = True
print("refined", cur, "refl", rf, flush=True)

# 出图
v, th, s, tx, ty = cur
R = np.array(fr["R"], float)
C = np.array(fr["C"], float)
th_r = np.radians(th)
M = np.array([[np.cos(th_r), -np.sin(th_r)], [np.sin(th_r), np.cos(th_r)]])
im = Image.open(PHOTO).convert("RGB")
dr = ImageDraw.Draw(im)
n = 0
for b in B:
    p = np.array(b["poly"], float)
    if rf:
        p[:, 1] = -p[:, 1]
    q = (M @ (p * s).T).T + np.array([tx, ty])
    z = b["base_z"] + 0.5 * b["height"]
    X = np.column_stack([q, np.full(len(q), z)])
    pc = (X - C) @ R.T
    if (pc[:, 2] < 1).any():
        continue
    u = fx * pc[:, 0] / pc[:, 2] + cx
    vv = fy * pc[:, 1] / pc[:, 2] + cy
    su, sv = u * imw / W, vv * imh / H
    if (su < 0).any() or (su > imw).any() or (sv < 0).any() or (sv > imh).any():
        continue
    dr.polygon([(float(x), float(y)) for x, y in zip(su, sv)], outline=(255, 0, 0), width=3)
    n += 1
im.save(OUT, quality=90)
json.dump(dict(score=v, theta=th, scale=s, tx=tx, ty=ty, refl=bool(rf), polys=n),
          open(OUT + ".json", "w"), indent=1)
print("wrote", OUT, "polys", n)
