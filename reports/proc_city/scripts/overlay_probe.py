import json
import os
import sys

import cv2
import numpy as np

ROOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
PHOTO = "/home/guo/data3/mea_0910_data/丽水/1_原始数据/无人机照片_小区"
OUT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/facade_tex"
os.makedirs(OUT, exist_ok=True)

# 读一个 PLY（ASCII 或 binary_little_endian）的前 N 个顶点
def read_ply_vertices(path, maxv=400000):
    with open(path, "rb") as f:
        head = []
        while True:
            line = f.readline()
            head.append(line)
            if b"end_header" in line:
                break
        n = 0
        fmt = b"ascii"
        for line in head:
            if line.startswith(b"element vertex"):
                n = int(line.split()[-1])
            if line.startswith(b"format"):
                fmt = line.split()[1]
        n = min(n, maxv)
        if fmt == b"ascii":
            V = np.array([list(map(float, f.readline().split()[:3])) for _ in range(n)])
        else:
            V = np.frombuffer(f.read(n * 12), np.float32).reshape(n, 3)
    return V.astype(np.float64)


ply = sys.argv[1]
V = read_ply_vertices(ply)
print("verts", V.shape, "z", round(V[:, 2].min(), 1), round(V[:, 2].max(), 1))

poses = json.load(open(f"{ROOT}/gate3/poses_local.json"))
v = poses["A"]
K = v["K"]
fx, fy, cx, cy = K[0], K[1], K[2], K[3]
fn, fr = list(v["frames"].items())[0]
R = np.array(fr["R_wc"], float)
C = np.array(fr["C"], float)
print("frame", fn, "C", np.round(C, 1))

path = None
for r, d, fs in os.walk(PHOTO):
    if fn in fs:
        path = os.path.join(r, fn)
        break
img = cv2.imread(path)
h, w = img.shape[:2]
sc = 8
small = cv2.resize(img, (w // sc, h // sc))

rng = np.random.default_rng(0)
sel = V[rng.choice(len(V), size=min(60000, len(V)), replace=False)]

for tag, M in (("Rd", None), ("RTd", None)):
    pass

for tag in ("R@d", "R.T@d"):
    canvas = small.copy()
    d = sel - C
    p = d @ R.T if tag == "R@d" else d @ R
    z = p[:, 2]
    ok = z > 1.0
    u = fx * p[ok, 0] / z[ok] + cx
    vv = fy * p[ok, 1] / z[ok] + cy
    inb = (u >= 0) & (u < w) & (vv >= 0) & (vv < h)
    uu = (u[inb] / sc).astype(int)
    vv2 = (vv[inb] / sc).astype(int)
    canvas[vv2, uu] = (0, 0, 255)
    print(tag, "in-image", int(inb.sum()), "of", int(ok.sum()))
    cv2.imwrite(os.path.join(OUT, f"overlay_{tag.replace('.', '')}.png"), canvas)

cv2.imwrite(os.path.join(OUT, "overlay_base.png"), small)
print("OVERLAY_OK")
