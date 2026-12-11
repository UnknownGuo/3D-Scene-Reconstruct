import json
import os

import cv2
import numpy as np

ROOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
PHOTO = "/home/guo/data3/mea_0910_data/丽水/1_原始数据/无人机照片_小区"
OUT = f"{ROOT}/facade_tex"

poses = json.load(open(f"{ROOT}/gate3/poses_local.json"))
bl = json.load(open(f"{ROOT}/fullA_build/buildings_split.json"))["buildings"]
bd = bl[1]
poly = np.array(bd["poly"], float)
z0, z1 = bd["base_z"], bd["base_z"] + bd["height"]
print("building", bd["id"], "poly", np.round(poly, 1).tolist(), "z", round(z0, 1), round(z1, 1))

idx = {}
for r, d, fs in os.walk(PHOTO):
    for f in fs:
        if f.lower().endswith(".jpg"):
            idx[f] = os.path.join(r, f)

X = np.array([[poly[0][0], poly[0][1], z0], [poly[1][0], poly[1][1], z0],
              [poly[2][0], poly[2][1], z0], [poly[3][0], poly[3][1], z0],
              [poly[0][0], poly[0][1], z1], [poly[1][0], poly[1][1], z1],
              [poly[2][0], poly[2][1], z1], [poly[3][0], poly[3][1], z1]])

for key in ("A",):
    v = poses[key]
    K = v["K"]
    fx, fy, cx, cy = K[0], K[1], K[2], K[3]
    wh = v["wh"]
    Rc = np.array(v["chain_R"], float)
    tc = np.array(v["chain_t"], float)
    for use_chain in (False, True):
        best = None
        for fn, fr in v["frames"].items():
            R = np.array(fr["R_wc"], float)
            C = np.array(fr["C"], float)
            if use_chain:
                C = Rc.T @ (C - tc)
            d = X - C
            p = d @ R.T
            if (p[:, 2] <= 2).any():
                continue
            u = fx * p[:, 0] / p[:, 2] + cx
            vv = fy * p[:, 1] / p[:, 2] + cy
            # 上沿四点与下沿四点都要在画面内
            if (u < 20).any() or (u > wh[0] - 20).any() or (vv < 20).any() or (vv > wh[1] - 20).any():
                continue
            area = abs((u[4] - u[0]) * (vv[5] - vv[1]) - (u[5] - u[1]) * (vv[4] - vv[0]))
            if best is None or area > best[0]:
                best = (area, fn, np.stack([u, vv], 1))
        tag = "chain" if use_chain else "nochain"
        if best is None:
            print(tag, "no frame with the building fully inside")
            continue
        area, fn, uv = best
        print(tag, fn, "area", round(area))
        img = cv2.imread(idx[fn])
        h, w = img.shape[:2]
        sc = 6
        small = cv2.resize(img, (w // sc, h // sc))
        pts = (uv / sc).astype(np.int32)
        cv2.polylines(small, [pts[:4]], True, (0, 0, 255), 2)
        cv2.polylines(small, [pts[4:]], True, (0, 255, 0), 2)
        for i in range(4):
            cv2.line(small, tuple(pts[i]), tuple(pts[i + 4]), (255, 0, 0), 2)
        out = f"{OUT}/quad_{tag}.jpg"
        cv2.imwrite(out, small)
        print("wrote", out)
print("QUAD2_OK")
