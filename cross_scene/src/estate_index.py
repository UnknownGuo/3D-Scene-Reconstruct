#!/usr/bin/env python3
"""Build XMP metadata index for ALL estate photos EXCEPT the 140 sealed A-test.

Sealed paths are never opened. Output: runs/meta/estate_meta.csv
"""
import csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from dji_meta import parse_one

ROOT = Path.home() / "data3/dji_data/溧水/倾斜摄影/小区"
FRAMES = Path.home() / "data2/colmap_dense/m1/frames.csv"
OUT = Path.home() / "data3/3D-Reconstruction/pipeline/runs/meta/estate_meta.csv"

sealed = {r["relative_path"] for r in csv.DictReader(open(FRAMES)) if r["split"] == "test"}
files = sorted([p for p in ROOT.rglob("*.JPG") if str(p.relative_to(ROOT)) not in sealed])
print(f"estate photos total on disk={len(list(ROOT.rglob('*.JPG')))}  parsing non-sealed={len(files)}")
from concurrent.futures import ProcessPoolExecutor
with ProcessPoolExecutor(12) as ex:
    recs = list(ex.map(parse_one, files, [ROOT] * len(files), chunksize=32))
cols = ["rel_path", "batch", "filename", "dt", "make", "model", "f35", "rtk_flag", "lat", "lon",
        "abs_alt", "rel_alt", "flight_yaw", "gimbal_yaw", "gimbal_pitch", "gimbal_roll", "ok"]
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in recs:
        w.writerow({k: r.get(k) for k in cols})
bad = [r["rel_path"] for r in recs if not r["ok"]]
print(f"indexed={len(recs)} no-position={len(bad)} -> {OUT}")
if bad:
    print("no-position sample:", bad[:5])
