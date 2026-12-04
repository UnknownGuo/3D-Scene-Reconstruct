#!/usr/bin/env python3
"""Gate1 产出 — 02_feature_stats.txt：从 DB 统计每图特征数分布。"""
import argparse
import json
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate0"))
from run_meta import collect, save  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    meta = collect("g1_feature_stats", extra={"args": vars(args)})
    con = sqlite3.connect(args.db)
    rows = con.execute("select k.rows, k.cols from keypoints k").fetchall()
    n_imgs = con.execute("select count(*) from images").fetchone()[0]
    n_pairs = con.execute("select count(*) from matches where rows>0").fetchone()[0]
    n_tvg = con.execute("select count(*) from two_view_geometries where rows>0").fetchone()[0]
    inl = con.execute("select sum(rows) from matches where rows>0").fetchone()[0]
    con.close()
    kp = np.array([r[0] for r in rows], dtype=float)
    dims = sorted({(r[0], r[1]) for r in rows})
    lines = [
        f"region: {args.tag}",
        f"images: {n_imgs}  keypoints_rows: {len(kp)}",
        f"keypoints per image: min={kp.min():.0f}  P25={np.percentile(kp,25):.0f}  median={np.median(kp):.0f}  P75={np.percentile(kp,75):.0f}  max={kp.max():.0f}  mean={kp.mean():.0f}",
        f"keypoint dims (rows,cols) set: {dims[:4]}{'...' if len(dims)>4 else ''}",
        f"matched pairs (matches.rows>0): {n_pairs}",
        f"two-view geometry pairs (>0): {n_tvg}",
        f"total inlier matches: {inl}",
    ]
    out = os.path.join(args.out_dir, "02_feature_stats.txt")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    meta["stats"] = {"lines": lines}
    save(meta, os.path.join(args.out_dir, "run_meta_feature_stats.json"))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
