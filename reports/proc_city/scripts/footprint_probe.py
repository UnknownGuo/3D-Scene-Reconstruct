"""Project building footprints into an original drone photo with its pose.

Usage: python3 footprint_probe.py <pose_file> <photo.png> <out.jpg> [swapxy]
"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

POSE, PHOTO, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SWAP = len(sys.argv) > 4 and sys.argv[4] == "1"
d = json.load(open(POSE))
B = json.load(open("buildings_split.json"))["buildings"]
K = d["K"]["A"]
fx, fy, cx, cy = K[0], K[1], K[2], K[3]
W, H = 8192, 5460
fr = d["frames"][1]
R = np.array(fr["R"]); C = np.array(fr["C"])
im = Image.open(PHOTO).convert("RGB")
s = im.width / W
dr = ImageDraw.Draw(im)
n = 0
for b in B:
    poly = np.array(b["poly"], float)
    if SWAP:
        poly = poly[:, ::-1]
    z = b["base_z"] + 0.5 * b["height"]
    P = np.column_stack([poly, np.full(len(poly), z)]) - C
    pc = P @ R.T
    if (pc[:, 2] < 1).any():
        continue
    u = fx * pc[:, 0] / pc[:, 2] + cx
    v = fy * pc[:, 1] / pc[:, 2] + cy
    if (u < 0).any() or (u > W).any() or (v < 0).any() or (v > H).any():
        continue
    dr.polygon([(float(a * s), float(bb * s)) for a, bb in zip(u, v)], outline=(255, 0, 0), width=3)
    n += 1
im.save(OUT, quality=90)
print("drawn", n, "->", OUT)
