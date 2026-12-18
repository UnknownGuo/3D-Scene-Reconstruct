#!/usr/bin/env python3
"""Build a geographic overview contact sheet from nadir thumbnails.

Samples one nadir photo per grid cell, draws it at its scaled position.
Used only for sample-block selection (non-sealed photos).
"""
import csv, math, sys
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def load(p):
    rows = []
    for r in csv.DictReader(open(p)):
        for k in ("lat", "lon", "rel_alt", "gimbal_yaw", "gimbal_pitch"):
            r[k] = float(r[k]) if r[k] else None
        rows.append(r)
    lat0 = sum(r["lat"] for r in rows) / len(rows)
    lon0 = sum(r["lon"] for r in rows) / len(rows)
    for r in rows:
        r["x"] = (r["lon"] - lon0) * math.cos(math.radians(lat0)) * 111320.0
        r["y"] = (r["lat"] - lat0) * 110540.0
    return rows, lat0, lon0


def main(meta_csv, root, out_png, cell=110.0, thumb=190):
    rows, lat0, lon0 = load(meta_csv)
    root = Path(root)
    print("models:", sorted({r["model"] for r in rows}), "f35:", sorted({r["f35"] for r in rows}))
    nad = [r for r in rows if r["gimbal_pitch"] and r["gimbal_pitch"] < -88]
    xs = [r["x"] for r in rows]
    ys = [r["y"] for r in rows]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    grid = {}
    for r in nad:
        k = (int((r["x"] - x0) // cell), int((r["y"] - y0) // cell))
        grid.setdefault(k, []).append(r)
    picked = {}
    for k, rs in grid.items():
        rs.sort(key=lambda r: r["filename"])
        picked[k] = rs[len(rs) // 2]
    gx = int((x1 - x0) // cell) + 2
    gy = int((y1 - y0) // cell) + 2
    W = gx * thumb
    H = gy * thumb
    canvas = Image.new("RGB", (W, H), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        font = ImageFont.load_default()
    for (cx, cy), r in picked.items():
        p = root / r["batch"] / r["filename"]
        try:
            with Image.open(p) as im:
                im.draft("RGB", (thumb, thumb))
                im.thumbnail((thumb - 8, thumb - 22))
                canvas.paste(im, (cx * thumb + 4, (gy - 1 - cy) * thumb + 4))
            draw.text((cx * thumb + 6, (gy - 1 - cy) * thumb + thumb - 18),
                      f"{cx},{gy-1-cy} {r['batch'][-4:]}#{r['filename'][-8:-4]}",
                      fill=(255, 230, 90), font=font)
        except Exception as e:
            print("skip", r["rel_path"], e)
    for i in range(gx + 1):
        draw.line([(i * thumb, 0), (i * thumb, H)], fill=(60, 60, 70), width=2)
    for j in range(gy + 1):
        draw.line([(0, j * thumb), (W, j * thumb)], fill=(60, 60, 70), width=2)
    draw.text((8, 4), f"cell={cell:.0f}m grid=({gx},{gy})  x0={x0:.0f} y0={y0:.0f} "
                      f"bottom-left=(x0,y0) top-right=({x1:.0f},{y1:.0f})",
              fill=(120, 255, 120), font=font)
    canvas.save(out_png)
    print(f"cells={len(picked)} nadir={len(nad)} -> {out_png} ({W}x{H})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 110.0)
