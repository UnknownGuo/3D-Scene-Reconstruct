"""Score candidate 2D coordinate conventions between scene frame and pose frame.

For each convention, project all building footprints with the pose and measure the
mean image-gradient magnitude inside them; buildings are textured, roads/grass are not.
"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

POSE, PHOTO = sys.argv[1], sys.argv[2]
d = json.load(open(POSE))
B = json.load(open("buildings_split.json"))["buildings"]
K = d["K"]["A"]
fx, fy, cx, cy = K[0], K[1], K[2], K[3]
W, H = 8192, 5460
img = Image.open(PHOTO).convert("L")
a = np.asarray(img, float)
s = img.width / W
gx = np.abs(np.diff(a, axis=1))[:-1, :]
gy = np.abs(np.diff(a, axis=0))[:, :-1]
grad = np.zeros_like(a)
grad[:-1, :-1] = np.hypot(gx, gy)
grad /= (np.percentile(grad, 99) + 1e-9)

for fr in d["frames"]:
    R = np.array(fr["R"])
    C = np.array(fr["C"])
    print("pose", fr["file"])
    for name, fn in (("as-is", lambda x, y: (x, y)), ("(y,x)", lambda x, y: (y, x)),
                     ("(-y,x)", lambda x, y: (-y, x)), ("(x,-y)", lambda x, y: (x, -y))):
        mask = Image.new("L", (img.width, img.height), 0)
        dr = ImageDraw.Draw(mask)
        n = 0
        for b in B:
            p = np.array(b["poly"], float)
            q = np.array([fn(x, y) for x, y in p])
            z = b["base_z"] + 0.5 * b["height"]
            P = np.column_stack([q, np.full(len(q), z)]) - C
            pc = P @ R.T
            if (pc[:, 2] < 1).any():
                continue
            u = fx * pc[:, 0] / pc[:, 2] + cx
            v = fy * pc[:, 1] / pc[:, 2] + cy
            if (u < 0).any() or (u > W).any() or (v < 0).any() or (v > H).any():
                continue
            dr.polygon([(float(x * s), float(y * s)) for x, y in zip(u, v)], fill=255)
            n += 1
        m = np.asarray(mask) > 0
        if not m.any():
            print(f"  {name:8s} no coverage")
            continue
        print(f"  {name:8s} polys {n:2d} area {int(m.sum()):7d} mean-grad {grad[m].mean():.3f}")
