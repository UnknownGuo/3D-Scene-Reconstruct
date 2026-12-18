#!/usr/bin/env python3
"""Summarize flight-line structure from a dji_meta CSV index."""
import csv, math, sys
from collections import defaultdict
from pathlib import Path


def load(p):
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        for k in ("lat", "lon", "abs_alt", "rel_alt", "gimbal_yaw", "gimbal_pitch", "rtk_flag"):
            r[k] = float(r[k]) if r[k] not in ("", "None", None) else None
    return rows


def local_xy(rows):
    lat0 = sum(r["lat"] for r in rows) / len(rows)
    lon0 = sum(r["lon"] for r in rows) / len(rows)
    for r in rows:
        r["x"] = (r["lon"] - lon0) * math.cos(math.radians(lat0)) * 111320.0
        r["y"] = (r["lat"] - lat0) * 110540.0
    return lat0, lon0


def main(p):
    rows = load(p)
    lat0, lon0 = local_xy(rows)
    by = defaultdict(list)
    for r in rows:
        by[r["batch"]].append(r)
    print(f"total={len(rows)}  center=({lat0:.6f},{lon0:.6f})")
    for b, rs in sorted(by.items()):
        xs = [r["x"] for r in rs]
        ys = [r["y"] for r in rs]
        alts = [r["rel_alt"] for r in rs if r["rel_alt"] is not None]
        pits = sorted({round(r["gimbal_pitch"]) for r in rs})
        yaws = sorted({round(r["gimbal_yaw"] / 30) * 30 for r in rs})
        rtk = sorted({r["rtk_flag"] for r in rs})
        # dominant gimbal yaw directions (coarse 15° bins, count)
        ybin = defaultdict(int)
        for r in rs:
            ybin[int((r["gimbal_yaw"] % 360) // 15) * 15] += 1
        top = sorted(ybin.items(), key=lambda kv: -kv[1])[:6]
        print(f"\n[{b}] n={len(rs)}")
        print(f"  span x=[{min(xs):.0f},{max(xs):.0f}] y=[{min(ys):.0f},{max(ys):.0f}] "
              f"rel_alt=[{min(alts):.0f},{max(alts):.0f}]m rtk={rtk}")
        print(f"  pitch={pits[:8]}  top_yaw_bins={top}")
        # flight lines: split by gimbal yaw changes > 30°
        line = 0
        prev = None
        segs = defaultdict(int)
        for r in sorted(rs, key=lambda r: r["filename"]):
            if prev is not None and abs(((r["gimbal_yaw"] - prev + 180) % 360) - 180) > 30:
                line += 1
            prev = r["gimbal_yaw"]
            segs[line] += 1
        print(f"  ~lines(yaw-split)={line + 1} sizes={list(segs.values())[:20]}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
