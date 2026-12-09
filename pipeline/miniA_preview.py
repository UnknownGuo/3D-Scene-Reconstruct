#!/usr/bin/env python3
"""Render 5 semantic previews (face-center point cloud) + legend for mini-A."""
import csv
import json
import math
import os

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

S = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
OUT = f"{S}/pilot_miniA_3d"
PLY = f"{OUT}/miniA_04_mesh_semantic.ply"
PREV = f"{OUT}/previews"
os.makedirs(PREV, exist_ok=True)
FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
PALETTE = np.array([
    [0, 0, 0], [180, 180, 185], [120, 190, 235], [235, 180, 120],
    [110, 110, 115], [70, 70, 74], [200, 200, 205], [160, 150, 140],
    [60, 140, 60], [80, 170, 80], [110, 200, 110], [150, 130, 90],
    [110, 110, 80], [60, 110, 200], [220, 60, 60], [250, 210, 60],
    [240, 150, 40], [180, 120, 90], [140, 230, 140], [230, 120, 190],
    [120, 220, 220], [190, 190, 60]], np.uint8)


def font(size, bold=True):
    return ImageFont.truetype(FB if bold else FR, size, index=0)


def load_ply():
    with open(PLY, "rb") as f:
        raw = f.read()
    idx = raw.find(b"end_header\n") + len(b"end_header\n")
    hdr = raw[:idx].decode("ascii", errors="ignore")
    nv = int([l for l in hdr.splitlines() if l.startswith("element vertex")][0].split()[-1])
    nf = int([l for l in hdr.splitlines() if l.startswith("element face")][0].split()[-1])
    vt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    ft = np.dtype([("n", "u1"), ("v", "<i4", (3,)), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    V = np.frombuffer(raw, dtype=vt, count=nv, offset=idx)
    F = np.frombuffer(raw, dtype=ft, count=nf, offset=idx + nv * vt.itemsize)
    P = np.stack([V["x"], V["y"], V["z"]], 1).astype(np.float64)
    faces = F["v"].astype(np.int64)
    fc = np.stack([F["r"], F["g"], F["b"]], 1).astype(np.float64) / 255.0
    centers = P[faces].mean(1)
    return centers, fc


def save_jpg(arr, title, path):
    im = Image.fromarray(arr.astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 50], fill=(255, 255, 255))
    d.text((14, 9), title, font=font(24, True), fill=(25, 25, 25))
    im.save(path, "JPEG", quality=86, optimize=True)


def main():
    P, C = load_ply()
    # 212k face centers keep the preview responsive while preserving density
    step = 4
    P = P[::step]; C = C[::step]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc.colors = o3d.utility.Vector3dVector(C)
    bb = pc.get_axis_aligned_bounding_box()
    center = bb.get_center(); ext = bb.get_extent(); diag = float(np.linalg.norm(ext))
    print("points", len(P), "center", center, "ext", ext, flush=True)

    views = [("top", "miniA 3D 语义 · 俯视",
              center + np.array([0, 0, 0.85 * diag]), np.array([0, 1, 0.0]))]
    for az in (45, 135, 225, 315):
        el = math.radians(30); a = math.radians(az); d = 0.72 * diag
        eye = center + d * np.array([math.cos(el) * math.cos(a),
                                     math.cos(el) * math.sin(a), math.sin(el)])
        views.append((f"oblique_{az:03d}", f"miniA 3D 语义 · 斜视 {az}°",
                      eye, np.array([0, 0, 1.0])))

    r = o3d.visualization.rendering.OffscreenRenderer(1200, 900)
    r.scene.set_background([1, 1, 1, 1])
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"; mat.base_color = [1, 1, 1, 1]; mat.point_size = 4.0
    r.scene.add_geometry("pc", pc, mat)
    r.scene.scene.set_sun_light([0, 0, -1], [1, 1, 1], 100000)
    try:
        r.scene.view.set_post_processing(False)
    except Exception:
        pass
    for name, title, eye, up in views:
        r.scene.camera.look_at(center, eye, up)
        arr = np.asarray(r.render_to_image())
        out = f"{PREV}/miniA_view_{name}.jpg"
        save_jpg(arr, title, out)
        print("preview", out, os.path.getsize(out) // 1024, "KB", flush=True)

    rows = [r for r in csv.DictReader(open(f"{OUT}/miniA_04_class_stats.csv", encoding="utf-8"))
            if int(r["faces"]) > 0]
    stats = json.load(open(f"{OUT}/miniA_04_class_stats.json", encoding="utf-8"))
    classes = [x["class"] for x in stats["classes"]]
    W = 1200; rowh = 40; ncol = 2
    H = 95 + rowh * ((len(rows) + ncol - 1) // ncol)
    im = Image.new("RGB", (W, H), (250, 250, 248))
    d = ImageDraw.Draw(im)
    d.text((24, 16), "miniA 3D 语义图例（面数 / 面占比）", font=font(28, True), fill=(20, 20, 20))
    for i, row in enumerate(rows):
        col = i // ((len(rows) + ncol - 1) // ncol)
        line = i % ((len(rows) + ncol - 1) // ncol)
        x = 30 + col * 570; y = 78 + line * rowh
        cid = 0 if row["class"] == "unknown" else (classes.index(row["class"]) if row["class"] in classes else 0)
        d.rectangle([x, y, x + 28, y + 26], fill=tuple(int(v) for v in PALETTE[min(cid, 21)]))
        d.text((x + 38, y - 2),
               f"{row['class']}  {int(row['faces']):,} / {float(row['face_ratio']) * 100:.2f}%",
               font=font(19, False), fill=(40, 40, 40))
    im.save(f"{OUT}/miniA_legend.jpg", "JPEG", quality=90, optimize=True)
    print("legend", os.path.getsize(f"{OUT}/miniA_legend.jpg") // 1024, "KB")


if __name__ == "__main__":
    main()
