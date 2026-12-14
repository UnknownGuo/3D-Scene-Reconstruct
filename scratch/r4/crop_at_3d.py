#!/usr/bin/env python3
"""Crop a full-resolution photo around a 3D point projected with the COLMAP model."""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import colmap_io  # noqa: E402

MODEL = "/home/guo/data2/colmap_dense/colmap80_2048/sparse"
MANIFEST = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/photo_split_manifest.csv"
PHOTO = "/home/guo/data3/dji_data/溧水/倾斜摄影/小区"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--point", required=True)
    ap.add_argument("--half", type=int, default=900)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pts = [float(x) for x in a.point.split(",")]
    m = colmap_io.ColmapModel.load(MODEL)
    img = m.by_name.get(a.image) or m.by_name.get(os.path.basename(a.image))
    if img is None:
        raise SystemExit(f"image not in model: {a.image}")
    cam = m.camera_for_image(img)
    uv, z = m.project(img, np.array([pts]))
    if z[0] <= 0:
        raise SystemExit(f"point behind camera: z={z[0]:.2f}")
    flights = {r["filename"]: r["flight"] for r in
               csv.DictReader(open(MANIFEST, encoding="utf-8"))}
    path = os.path.join(PHOTO, flights[a.image], a.image)
    im = cv2.imread(path)
    if im is None:
        raise SystemExit(f"cannot read {path}")
    s = im.shape[1] / float(cam["width"])
    u, v = int(round(uv[0, 0] * s)), int(round(uv[0, 1] * s))
    x0, x1 = max(0, u - a.half), min(im.shape[1], u + a.half)
    y0, y1 = max(0, v - a.half), min(im.shape[0], v + a.half)
    crop = np.ascontiguousarray(im[y0:y1, x0:x1].copy())
    cv2.drawMarker(crop, (u - x0, v - y0), (0, 0, 255), cv2.MARKER_CROSS, 60, 4)
    cv2.putText(crop, f"{a.image} uv=({u},{v})", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cv2.imwrite(a.out, crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(a.out, crop.shape, "uv", u, v, "z", round(float(z[0]), 1))


if __name__ == "__main__":
    main()
