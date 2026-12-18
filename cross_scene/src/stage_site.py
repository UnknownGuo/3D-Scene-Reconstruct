#!/usr/bin/env python3
"""Stage a site's registered images with ASCII names for Windows transfer.

Copies images referenced by sparse_metric_txt/images.txt into
runs/<site>/t05_r1/stage/images/<site>_<NNNN>.JPG, rewrites images.txt
names accordingly, and records stage/name_map.json.
"""
import json, shutil, sys
from pathlib import Path

run = Path(sys.argv[1])
site = sys.argv[2]
lines = [l for l in (run / "sparse_metric_txt/images.txt").read_text().splitlines()
         if l.strip() and not l.startswith("#")]
pairs = [(lines[i], lines[i+1] if i+1 < len(lines) else "") for i in range(0, len(lines), 2)]
stage = run / "stage"
(stage / "images").mkdir(parents=True, exist_ok=True)
mapping = {}
out = []
for k, (head, track) in enumerate(pairs):
    f = head.split()
    name = f[-1]
    new = f"{site}_{k:04d}.JPG"
    src = run / "images" / name
    dst = stage / "images" / new
    if not dst.exists():
        shutil.copyfile(src, dst)
    f[-1] = new
    out.append(" ".join(f))
    out.append(track)
    mapping[new] = name
(stage / "sparse_metric_txt").mkdir(exist_ok=True)
(stage / "sparse_metric_txt" / "images.txt").write_text("\n".join(out) + "\n")
shutil.copyfile(run / "sparse_metric_txt/cameras.txt", stage / "sparse_metric_txt/cameras.txt")
shutil.copyfile(run / "sparse_metric_txt/points3D.txt", stage / "sparse_metric_txt/points3D.txt")
(stage / "name_map.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=1))
n = len(pairs)
tot = sum((stage / "images" / f"{site}_{k:04d}.JPG").stat().st_size for k in range(n))
print(f"staged {n} images, {tot/1e9:.2f} GB -> {stage}")
