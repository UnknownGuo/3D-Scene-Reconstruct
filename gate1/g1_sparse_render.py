#!/usr/bin/env python3
"""Gate1 产出 — 稀疏模型俯视/侧视渲染 PNG（点云+相机轨迹）。"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate0"))
from run_meta import collect, save  # noqa: E402
from g1_model_io import read_points3D_bin, camera_centers  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--limit", type=int, default=150000)
    ap.add_argument("--chain-to-local", action="store_true",
                    help="用 RTK 先验 Kabsch 把模型变换到冻结局部系再渲染（ECEF 模型用）")
    args = ap.parse_args()
    meta = collect("g1_sparse_render", extra={"args": vars(args)})
    pts = read_points3D_bin(os.path.join(args.model, "points3D.bin"))
    C, _ = camera_centers(args.model)
    if args.chain_to_local:
        import pickle, csv
        from g1_benchmark import kabsch
        prior = pickle.load(open("/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_建筑孪生v7/poses/prior_cams_all.pkl", "rb"))
        priors = {e["file"].split("/")[-1]: np.array(e["C"]) for e in prior}
        names = [n for n in C if n in priors]
        M = np.array([C[n] for n in names]); P = np.array([priors[n] for n in names])
        R, t = kabsch(M, P)
        C = {n: R @ c + t for n, c in C.items()}
    xyz = np.array([p["xyz"] for p in pts.values()])
    if args.chain_to_local:
        xyz = (R @ xyz.T).T + t
    rgb = np.array([p["rgb"] for p in pts.values()]) / 255.0
    if len(xyz) > args.limit:
        idx = np.random.default_rng(0).choice(len(xyz), args.limit, replace=False)
        xyz, rgb = xyz[idx], rgb[idx]
    fig, axes = plt.subplots(1, 2, figsize=(22, 9), dpi=140)
    for ax, (i, j), lab in ((axes[0], (0, 1), "x/y 俯视"), (axes[1], (0, 2), "x/z 侧视")):
        ax.scatter(xyz[:, i], xyz[:, j], s=0.3, c=rgb, alpha=0.5)
        ax.scatter([c[i] for c in C.values()], [c[j] for c in C.values()], s=2, c="red", label=f"cameras ({len(C)})")
        ax.set_aspect("equal")
        ax.set_xlabel(lab.split()[0]); ax.set_title(lab)
        ax.legend(fontsize=8)
    fig.suptitle(args.title or os.path.basename(args.model), fontsize=13)
    fig.savefig(args.out, bbox_inches="tight")
    plt.close(fig)
    meta["n_points"] = len(pts); meta["n_cameras"] = len(C)
    save(meta, os.path.join(os.path.dirname(args.out), "run_meta_sparse_render.json"))
    print("[render]", args.out, flush=True)


if __name__ == "__main__":
    main()
