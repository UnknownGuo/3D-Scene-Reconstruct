#!/usr/bin/env python3
"""R5-A1: unannotated and annotated target photos, correct aspect ratio."""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import colmap_io  # noqa: E402

MODEL = "/home/guo/data2/colmap_dense/colmap80_2048/sparse"
IMG_DIR = os.path.join(REPO, "runs", "r5", "a1", "images")
OUT = os.path.join(REPO, "runs", "r5", "a1")
VIEWS = ["DJI_20260730091225_0713.JPG", "DJI_20260730091254_0745.JPG",
         "DJI_20260730085940_0995.JPG", "DJI_20260730091755_0040.JPG",
         "DJI_20260730090538_0330.JPG"]
A = np.array([-4.5, 339.0, -60.0]); B = np.array([-38.9, 393.4, -60.0])
PLAY = np.array([-25.8, 366.2, -108.3])
A_SOUTH = np.array([[-26.1, 328.9, -100], [17.2, 328.9, -100],
                    [17.2, 328.9, -35], [-26.1, 328.9, -35]], float)


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def arrow(d, p0, p1, color, w=3):
    d.line([p0, p1], fill=color, width=w)
    ang = np.arctan2(p1[1] - p0[1], p1[0] - p0[0])
    for da in (2.6, -2.6):
        q = (p1[0] + 14 * np.cos(ang + da), p1[1] + 14 * np.sin(ang + da))
        d.line([p1, q], fill=color, width=w)


def label(d, xy, text, color, f):
    x, y = xy
    bbox = d.textbbox((0, 0), text, font=f)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.rectangle([x - 4, y - 3, x + w + 4, y + h + 3], fill=(255, 255, 255), outline=color, width=2)
    d.text((x, y), text, fill=color, font=f)


def north_arrow(d, m, img, cam, C, f):
    # direction of local +y on the image, from the camera-centre ground point
    p0 = np.array([C[0], C[1], -108.0])
    p1 = p0 + np.array([0.0, 50.0, 0.0])
    uv0, z0 = m.project(img, p0[None, :]); uv1, z1 = m.project(img, p1[None, :])
    if z0[0] <= 0 or z1[0] <= 0:
        return
    q0 = (float(uv0[0, 0]), float(uv0[0, 1])); q1 = (float(uv1[0, 0]), float(uv1[0, 1]))
    v = np.array(q1) - np.array(q0); n = np.linalg.norm(v)
    if n == 0:
        return
    v = v / n * 70
    start = (40, cam["height"] - 60); end = (start[0] + v[0], start[1] + v[1])
    arrow(d, start, end, (0, 0, 0), 3)
    d.text((end[0] + 4, end[1] - 10), "N", fill=(0, 0, 0), font=f)


def main():
    m = colmap_io.ColmapModel.load(MODEL)
    os.makedirs(os.path.join(OUT, "annotated"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "crops"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "original"), exist_ok=True)
    f14 = font(22); f18 = font(28); f24 = font(34)
    meta = {}
    for name in VIEWS:
        img = m.by_name[name]; cam = m.camera_for_image(img); R, t, C = m.pose(img)
        src = os.path.join(IMG_DIR, name)
        im = Image.open(src).convert("RGB")
        assert im.size == (cam["width"], cam["height"]), (name, im.size, cam)
        im.save(os.path.join(OUT, "original", name), quality=95)
        ann = im.copy(); d = ImageDraw.Draw(ann)
        ua, za = m.project(img, A[None, :]); ub, zb = m.project(img, B[None, :])
        up, zp = m.project(img, PLAY[None, :])
        ua, ub, up = ua[0], ub[0], up[0]
        d.text((8, 8), f"{name}  {cam['width']}x{cam['height']}  full frame (no stretch)",
               fill=(0, 0, 0), font=f14)
        d.text((8, 34), "A=red id18 (south slab)   B=blue id40 (north slab)   playground=green",
               fill=(0, 0, 0), font=f14)
        # playground ring
        r = 70
        d.ellipse([up[0] - r, up[1] - r, up[0] + r, up[1] + r], outline=(0, 160, 0), width=3)
        label(d, (up[0] + 80, up[1] - 20), "playground", (0, 130, 0), f18)
        # A and B arrows from margins
        arrow(d, (40, 150), (ua[0], ua[1]), (220, 0, 0), 4)
        label(d, (30, 112), "A  id18", (200, 0, 0), f24)
        arrow(d, (cam["width"] - 260, 130), (ub[0], ub[1]), (0, 0, 220), 4)
        label(d, (cam["width"] - 270, 92), "B  id40", (0, 0, 200), f24)
        # visible A south facade polygon only in the seed view (4/4 corners)
        if name.endswith("085940_0995.JPG"):
            uv, z = m.project(img, A_SOUTH)
            pts = [(float(x), float(y)) for x, y in uv]
            d.polygon(pts, outline=(220, 0, 0), width=5)
            label(d, (pts[3][0] + 8, pts[3][1] + 8), "A south facade (visible, 4/4 corners)", (200, 0, 0), f14)
            d.text((ub[0] + 10, ub[1] - 40), "B: behind A / left edge", fill=(0, 0, 200), font=f14)
        if name.endswith("090538_0330.JPG"):
            uv, z = m.project(img, np.array([[-4.5, 339.0, -27.0]]))
            p = (float(uv[0, 0]), float(uv[0, 1]))
            arrow(d, (p[0] + 160, p[1] - 120), p, (200, 0, 0), 4)
            label(d, (p[0] + 168, p[1] - 160), "A roof/parapet (visible)", (200, 0, 0), f14)
        north_arrow(d, m, img, cam, C, f18)
        d.text((8, cam["height"] - 34), "original orientation preserved; no crop, no resize",
               fill=(0, 0, 0), font=f14)
        ann.save(os.path.join(OUT, "annotated", name), quality=95)
        meta[name] = {"camera": cam, "C": [round(float(x), 3) for x in C],
                      "A_uv": [round(float(x), 1) for x in ua],
                      "B_uv": [round(float(x), 1) for x in ub],
                      "P_uv": [round(float(x), 1) for x in up],
                      "image_size": list(im.size), "aspect": round(im.size[0] / im.size[1], 4)}
        # crops
        if name.endswith("085940_0995.JPG"):
            box = (max(0, int(ua[0]) - 380), max(0, int(ua[1]) - 300),
                   min(im.size[0], int(ua[0]) + 380), min(im.size[1], int(ua[1]) + 300))
            ann.crop(box).resize(((box[2] - box[0]) * 2, (box[3] - box[1]) * 2), Image.LANCZOS).save(
                os.path.join(OUT, "crops", "0995_A_facade_x2.jpg"), quality=95)
        if name.endswith("090538_0330.JPG"):
            box = (max(0, int(ua[0]) - 300), max(0, int(ua[1]) - 260),
                   min(im.size[0], int(ua[0]) + 300), min(im.size[1], int(ua[1]) + 260))
            ann.crop(box).resize(((box[2] - box[0]) * 2, (box[3] - box[1]) * 2), Image.LANCZOS).save(
                os.path.join(OUT, "crops", "0330_A_roof_x2.jpg"), quality=95)
    json.dump(meta, open(os.path.join(OUT, "a1_meta.json"), "w"), ensure_ascii=False, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
