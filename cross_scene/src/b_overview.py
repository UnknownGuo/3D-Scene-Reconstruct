#!/usr/bin/env python3
"""B-candidate overview sheet (file-level isolation only, per user decision).

Candidates = B list minus A-intersection (214) minus renamed copies (0).
One most-vertical photo per 100 m audit-frame cell.
"""
import csv, math
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

GATE = Path.home() / "data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1"
ROOT = Path.home() / "data3/dji_data/倾斜摄影/小区" if False else Path.home() / "data3/dji_data/溧水/倾斜摄影/小区"
OUT = Path.home() / "data3/3D-Reconstruction/pipeline/runs/t02_b_zone"


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


A = {l.strip() for l in open(GATE / "A/image_list.txt") if l.strip()}
B = [l.strip() for l in open(GATE / "B/image_list.txt") if l.strip()]
cand = [p for p in B if p not in A]
meta = {r["rel_path"]: r for r in csv.DictReader(open(Path.home() / "data3/3D-Reconstruction/pipeline/runs/meta/estate_meta.csv"))}
audit_b = {r["file"]: r for r in csv.DictReader(open(GATE / "B/01_rtk_audit.csv"))}

cell, thumb = 100.0, 200
grid = defaultdict(list)
for p in cand:
    r = audit_b[p]
    m = meta.get(p)
    if m is None:
        continue
    cx, cy = fnum(r["local_x"]), fnum(r["local_y"])
    pitch = fnum(m["gimbal_pitch"])
    if cx is None or cy is None or pitch is None:
        continue
    grid[(int(cx // cell), int(cy // cell))].append((pitch, p, m))

xs = [k[0] for k in grid]
ys = [k[1] for k in grid]
gx = max(xs) - min(xs) + 1
gy = max(ys) - min(ys) + 1
ox, oy = min(xs), min(ys)
canvas = Image.new("RGB", (gx * thumb, gy * thumb), (24, 24, 28))
draw = ImageDraw.Draw(canvas)
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
except Exception:
    font = ImageFont.load_default()
used_cells = 0
for (i, j), lst in grid.items():
    lst.sort(key=lambda t: t[0])  # most vertical first (pitch most negative)
    pitch, p, m = lst[0]
    f = ROOT / p
    if not f.exists():
        continue
    with Image.open(f) as im:
        im.draft("RGB", (thumb, thumb))
        im.thumbnail((thumb - 10, thumb - 24))
        canvas.paste(im, ((i - ox) * thumb + 5, (gy - 1 - (j - oy)) * thumb + 5))
    used_cells += 1
    draw.text(((i - ox) * thumb + 8, (gy - 1 - (j - oy)) * thumb + thumb - 22),
              f"({i},{j})p{pitch:.0f}", fill=(255, 230, 90), font=font)
for ii in range(gx + 1):
    draw.line([(ii * thumb, 0), (ii * thumb, gy * thumb)], fill=(60, 60, 70), width=2)
for jj in range(gy + 1):
    draw.line([(0, jj * thumb), (gx * thumb, jj * thumb)], fill=(60, 60, 70), width=2)
draw.text((10, 4), f"B-candidates grid cell={cell:.0f}m origin=({ox*cell:.0f},{oy*cell:.0f})m audit-frame, cy bottom=0",
          fill=(120, 255, 120), font=font)
canvas.save(OUT / "b_overview.png")
print(f"candidates={len(cand)} cells-with-photo={used_cells} -> {OUT/'b_overview.png'} ({gx*thumb}x{gy*thumb})")
