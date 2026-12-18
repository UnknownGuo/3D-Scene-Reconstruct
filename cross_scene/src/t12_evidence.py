#!/usr/bin/env python3
"""Assemble the T12 same-view evidence strip: source nadir / fused cloud
top view (class colours) / coarse-model render."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

PIPE = Path.home() / "data3/3D-Reconstruction/pipeline"
CLS_RGB = {0: (60, 60, 64), 1: (220, 60, 60), 2: (90, 90, 95), 3: (40, 150, 40),
           4: (110, 170, 70), 5: (150, 120, 80), 6: (50, 100, 220), 7: (230, 200, 60)}


def cloud_view(site):
    root = PIPE / f"runs/{site}/t06_r1"
    fp = root / "from5090/fused.ply"
    if not fp.exists():
        fp = root / "fused.ply"
    with open(fp, "rb") as f:
        lines = []
        while True:
            ln = f.readline().decode().strip()
            lines.append(ln)
            if ln == "end_header":
                break
        nv = int([l for l in lines if l.startswith("element vertex")][0].split()[-1])
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                       ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                       ("r", "u1"), ("g", "u1"), ("b", "u1")])
        a = np.frombuffer(f.read(nv * dt.itemsize), dtype=dt)
    xyz = np.stack([a["x"], a["y"], a["z"]], 1)
    L = np.load(PIPE / f"runs/{site}/t07_r4/vote/labels.npz")
    cls, vw = L["point_class"], L["point_views"]
    frz = json.loads((PIPE / f"runs/{site}/freeze/freeze_v1.json").read_text())
    rect = frz.get("rect_xy_m") or frz.get("rect_xy_m_audit_frame")
    x0, x1, y0, y1 = rect
    m = np.logical_and.reduce([xyz[:, 0] >= x0, xyz[:, 0] <= x1, xyz[:, 1] >= y0, xyz[:, 1] <= y1])
    W = 900
    sc = W / (x1 - x0)
    img = np.zeros((W, W, 3), np.uint8)
    img[:] = (28, 28, 32)
    xs = ((xyz[m][:, 0] - x0) * sc).astype(int)
    ys = (W - 1 - (xyz[m][:, 1] - y0) * sc).astype(int)
    ok = np.logical_and.reduce([xs >= 0, xs < W, ys >= 0, ys < W])
    for px, py, c in zip(xs[ok], ys[ok], cls[m][ok]):
        img[py, px] = CLS_RGB[int(c)]
    return Image.fromarray(img)


def main(site):
    frz = json.loads((PIPE / f"runs/{site}/freeze/freeze_v1.json").read_text())
    rect = frz.get("rect_xy_m") or frz.get("rect_xy_m_audit_frame")
    x0, x1, y0, y1 = rect
    # source nadir: middle nadir photo of the modeling pool
    import math
    mod = [p for p in frz["photos"] if p["group"] == "modeling" and p.get("gimbal_pitch") and p["gimbal_pitch"] < -88]
    mod.sort(key=lambda p: (p["x"], p["y"]))
    mid = mod[len(mod) // 2]
    import os
    root = os.path.expanduser(json.loads((PIPE / f"configs/site_{site}.json").read_text())["photos_root"])
    f = Path(root) / mid["rel_path"]
    src_im = Image.open(f)
    src_im.thumbnail((900, 900))
    cloud = cloud_view(site)
    model = Image.open(PIPE / f"runs/{site}/t12_render_top.png")
    try:
        clean = Image.open(PIPE / f"runs/{site}/t12_render_clean.png")
    except FileNotFoundError:
        clean = None
    Wc = 3660 if clean else 2740
    canvas = Image.new("RGB", (Wc, 930), (18, 18, 20))
    d = ImageDraw.Draw(canvas)
    panels = [(src_im, "source nadir"), (cloud, "fused cloud (classes)"), (model, "coarse model top")]
    if clean:
        panels.append((clean, "coarse model, inferred/placeholder hidden"))
    for i, (im, cap) in enumerate(panels):
        canvas.paste(im.resize((900, 900)), (10 + i * 910, 28))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception:
        font = None
    caps = ["source nadir (modeling pool)", "fused cloud, class colours", "coarse model, workbench top"]
    if clean:
        caps.append("coarse model, inferred/placeholder OFF")
    for i, cap in enumerate(caps):
        d.text((14 + i * 910, 2), cap, fill=(240, 240, 240), font=font)
    out = PIPE / f"runs/{site}/t12_evidence_strip.jpg"
    canvas.save(out, quality=88)
    print("evidence strip ->", out)


from PIL import ImageFont
if __name__ == "__main__":
    main(sys.argv[1])
