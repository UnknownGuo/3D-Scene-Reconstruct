"""Project Terra mesh vertices into an original photo to verify pose alignment.

Runs anywhere with numpy+PIL. Usage:
  python3 mesh_overlay.py <pose.json> <photo.jpg|png> <out.jpg> <ply> [n]
"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

POSE, PHOTO, OUT, PLY = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 40000

d = json.load(open(POSE))
K = d["K"]["A"]
fx, fy, cx, cy = K[0], K[1], K[2], K[3]
W, H = 8192, 5460
fr = d["frames"][1]
R = np.array(fr["R"], float)
C = np.array(fr["C"], float)
print("pose", fr["file"], "C", np.round(C, 1))


def read_ply(path, maxv):
    with open(path, "rb") as f:
        head = []
        while True:
            line = f.readline()
            head.append(line)
            if b"end_header" in line:
                break
        n = 0
        fmt = b"binary_little_endian"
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


V = read_ply(PLY, N)
print("verts", V.shape)
P = V - C
pc = P @ R.T
ok = pc[:, 2] > 2
u = fx * pc[ok, 0] / pc[ok, 2] + cx
v = fy * pc[ok, 1] / pc[ok, 2] + cy
inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
print("in front", int(ok.sum()), "in image", int(inb.sum()), f"({100*inb.sum()/max(ok.sum(),1):.1f}%)")

im = Image.open(PHOTO).convert("RGB")
s = im.width / W
dr = ImageDraw.Draw(im)
uu = (u[inb] * s).astype(np.int32)
vv = (v[inb] * s).astype(np.int32)
for x, y in zip(uu[:20000], vv[:20000]):
    dr.point((int(x), int(y)), fill=(255, 0, 0))
im.save(OUT, quality=90)
print("wrote", OUT, im.size, "dots", min(len(uu), 20000))
