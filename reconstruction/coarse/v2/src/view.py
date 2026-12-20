"""Orthographic previews from precisely the same meshes/wheel transforms that are written to Blender.
The CPU renderer is a z-buffer with per-category colour and simple directional face shading."""

import cv2
import numpy as np
from PIL import Image

from art import text
from common import Scene
from geo import draw, join


def unit(v):
    return np.array(v, float) / np.linalg.norm(v)


def basis(eye):
    z = unit(eye)
    x = unit(np.cross([0, 0, 1], z)) if np.linalg.norm(z[:2]) > 1e-8 else np.array([1, 0, 0])
    return np.array([x, np.cross(x, z), -z])


def pose(v, eye, width, height, margin=0.034, roi=None):
    b = basis(eye)
    points = v @ b.T
    if roi is None:
        lo = points[:, :2].min(0)
        hi = points[:, :2].max(0)
    else:
        q = np.asarray(roi) @ b.T
        lo = q[:, :2].min(0)
        hi = q[:, :2].max(0)
    scale = min(np.array([width, height]) / (hi - lo)) * (1 - 2 * margin)
    return dict(
        eye=eye, b=b, centre=(lo + hi) / 2, scale=scale, extent=hi - lo, width=width, height=height
    )


class Paint:
    def __init__(self, s):
        self.s = s
        self.v, self.f, self.c, self.oid, self.meta = join(s, ["terrain","buildings","trees","vehicles","levels"])
        self.pal = np.array(s.evidence()["colors"], "u1")
        self.shade = self.illum()

    def illum(self):
        x = self.v
        f = self.f
        n = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)
        sun = unit([-0.68, -0.14, 0.86]).astype("f")
        brightness = np.clip((n @ sun) * 0.27 + 0.78, 0.54, 1.06)
        h = np.isin(self.c, [0, 2, 4, 5, 6])
        brightness[h] = np.clip(0.91 + n[h] @ sun * 0.113, 0.85, 1.05)
        c = self.pal[self.c] * brightness[:, None]
        return np.uint8(np.clip(c, 0, 255))

    def picture(
        self, eye, w, h, ss=1, margin=0.04, roi=None, plan=False, bg=(249, 250, 250), outlines=True
    ):
        m = pose(self.v, eye, w, h, margin, roi)
        xyz = self.v @ m["b"].T
        xyz[:, :2] = ((xyz[:, :2] - m["centre"]) * m["scale"] + [w * 0.5, h * 0.5]) * ss
        xyz[:, 2] += np.max(np.abs(xyz[:, 2])) + 200.0
        ids, z = draw(w * ss, h * ss, xyz, self.f)
        inside = ids >= 0
        palette = self.pal[self.c] if plan else self.shade
        img = palette[ids]
        img[~inside] = bg
        if outlines:
            iz = np.where(inside, z, 1e8)
            dilate = cv2.dilate(iz, np.ones((3, 3), "u1"))
            border = inside & ((dilate - iz) > max(0.9, 1.75 / (m["scale"] * ss)))
            if plan:
                border &= np.isin(self.c[ids], [1, 3, 7])
            img[border] = np.uint8(img[border] * 0.75)
        if ss > 1:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        return Image.fromarray(img), m


def examine(s):
    p = Paint(s)
    page = Image.new("RGB", (1800, 1920), "white")
    for i, eye in enumerate(
        [
            (0.65, -1, 1.00),
            (-0.77, -1, 1.05),
            (1, -0.33, 1.07),
            (-1, -0.08, 0.97),
            (0.2, -1, 1.3),
            (-0.45, 1, 1.38),
        ]
    ):
        b, m = p.picture(eye, 900, 610)
        x = i % 2 * 900
        y = i // 2 * 640
        page.paste(b, (x, y))
        text(page, x + 30, y + 22, str(eye), 22)
    page.save(s.work / "compare.jpg", quality=90)


if __name__ == "__main__":
    examine(Scene())
