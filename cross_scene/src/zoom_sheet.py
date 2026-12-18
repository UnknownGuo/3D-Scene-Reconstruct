#!/usr/bin/env python3
"""Zoomed nadir contact sheet for a sub-region (block selection aid)."""
import csv, math, sys
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def load(p):
    rows = []
    for r in csv.DictReader(open(p)):
        for k in ("lat", "lon", "gimbal_yaw", "gimbal_pitch"):
            r[k] = float(r[k]) if r[k] else None
        rows.append(r)
    lat0 = sum(r["lat"] for r in rows) / len(rows)
    lon0 = sum(r["lon"] for r in rows) / len(rows)
    for r in rows:
        r["x"] = (r["lon"] - lon0) * math.cos(math.radians(lat0)) * 111320.0
        r["y"] = (r["lat"] - lat0) * 110540.0
    return rows


def main(meta_csv, root, out_png, x0, x1, y0, y1, cell=65.0, thumb=300):
    rows = load(meta_csv)
    nad = [r for r in rows if r["gimbal_pitch"] and r["gimbal_pitch"] < -88
           and x0 - 40 <= r["x"] <= x1 + 40 and y0 - 40 <= r["y"] <= y1 + 40]
    grid = defaultdict(list)
    for r in nad:
        grid[(int((r["x"] - x0) // cell), int((r["y"] - y0) // cell))].append(r)
    gx = int((x1 - x0) // cell) + 1
    gy = int((y1 - y0) // cell) + 1
    canvas = Image.new("RGB", (gx * thumb, gy * thumb), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    root = Path(root)
    for (cx, cy), rs in grid.items():
        rs.sort(key=lambda r: r["filename"])
        r = rs[len(rs) // 2]
        p = root / r["batch"] / r["filename"]
        with Image.open(p) as im:
            im.draft("RGB", (thumb, thumb))
            im.thumbnail((thumb - 10, thumb - 26))
            canvas.paste(im, (cx * thumb + 5, (gy - 1 - cy) * thumb + 5))
        draw.text((cx * thumb + 8, (gy - 1 - cy) * thumb + thumb - 24),
                  f"({cx},{cy})", fill=(255, 230, 90), font=font)
    for i in range(gx + 1):
        draw.line([(i * thumb, 0), (i * thumb, gy * thumb)], fill=(60, 60, 70), width=3)
    for j in range(gy + 1):
        draw.line([(0, j * thumb), (gx * thumb, j * thumb)], fill=(60, 60, 70), width=3)
    draw.text((10, 6), f"x[{x0},{x1}] y[{y0},{y1}] cell={cell:.0f}m cols={gx} rows={gy}",
              fill=(120, 255, 120), font=font)
    canvas.save(out_png)
    print(f"cells={len(grid)} -> {out_png} ({gx*thumb}x{gy*thumb})")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], float(a[4]), float(a[5]), float(a[6]), float(a[7]))
