#!/usr/bin/env python3
"""Full-A multi-view preview + material area bars from the C2D attributes."""
import argparse
import csv
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, "/home/guo/data/南航读博/19.code/3D-Scene-Construct/reports/pilot_miniA_3d/ablation_roofgate/scripts")
import fullA_export as X  # noqa: E402

PALETTE = np.array([
    [200, 200, 200], [180, 180, 185], [120, 190, 235], [235, 180, 120],
    [110, 110, 115], [70, 70, 74], [200, 200, 205], [160, 150, 140],
    [60, 140, 60], [80, 170, 80], [110, 200, 110], [150, 130, 90],
    [130, 110, 80], [60, 110, 200], [220, 60, 60], [250, 210, 60],
    [240, 150, 40], [180, 120, 90], [140, 230, 140], [230, 120, 190],
    [120, 220, 220], [190, 190, 60]], np.uint8)


def view_axes(azim_deg, elev_deg):
    th, ph = np.radians(azim_deg), np.radians(elev_deg)
    d = np.array([np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), np.sin(ph)])
    right = np.array([-np.sin(th), np.cos(th), 0.0])
    up = np.cross(d, right)
    return d, right, up


def draw(ax, P, C, azim, elev, title, s=0.35, bg="white"):
    d, right, up = view_axes(azim, elev)
    u = P @ right
    v = P @ up
    depth = P @ d
    o = np.argsort(depth)
    ax.scatter(u[o], v[o], c=C[o] / 255.0, s=s, linewidths=0, rasterized=True)
    ax.set_aspect("equal")
    ax.set_facecolor(bg)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=13)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=900000)
    a = ap.parse_args()

    blocks, V, F = X.load_region("A")
    lab = np.load(a.npz)["label_id"].astype(np.int32)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = np.linalg.norm(fn, axis=1) / 2
    fc = V[F].mean(1).astype(np.float64)

    rng = np.random.default_rng(20261211)
    idx = rng.choice(len(F), size=min(a.n, len(F)), replace=False)
    P = fc[idx]
    L = lab[idx]
    P = P - P.mean(0)
    C = PALETTE[np.clip(L, 0, len(PALETTE) - 1)]

    vocab = json.load(open(X.VOCAB, encoding="utf-8"))
    classes = [c["label"] for c in vocab["classes"]]

    fig = plt.figure(figsize=(20, 15))
    ax1 = fig.add_subplot(2, 2, 1)
    draw(ax1, P, C, -90, 90, f"top view — C2D (H=3), {len(F):,} faces, {area.sum():,.0f} m²")
    ax2 = fig.add_subplot(2, 2, 2)
    draw(ax2, P, C, -110, 22, "oblique from south-west (az -110°, el 22°)")
    ax3 = fig.add_subplot(2, 2, 3)
    C2 = np.where((L == 0)[:, None], np.array([220, 40, 40], np.uint8),
                  np.array([205, 205, 205], np.uint8))
    draw(ax3, P, C2, -90, 90, "unknown faces highlighted (red) — %.1f%% of area"
         % (100 * area[lab == 0].sum() / area.sum()))

    ax4 = fig.add_subplot(2, 2, 4)
    ids, cnt = np.unique(lab, return_counts=True)
    ar = {int(i): float(area[lab == i].sum()) for i in ids}
    top = sorted([(i, v) for i, v in ar.items() if i > 0], key=lambda t: -t[1])[:12]
    names = ["unknown"] + [classes[i - 1] for i, _ in top]
    vals = [ar.get(0, 0.0)] + [v for _, v in top]
    cols = [PALETTE[0]] + [PALETTE[i] for i, _ in top]
    y = np.arange(len(names))
    ax4.barh(y, vals, color=np.array(cols) / 255.0, edgecolor="0.4", linewidth=0.4)
    ax4.set_yticks(y); ax4.set_yticklabels(names, fontsize=9)
    ax4.invert_yaxis()
    ax4.set_xlabel("area [m²]")
    ax4.set_title("class area (top 12 + unknown)")
    for yy, vv in zip(y, vals):
        ax4.text(vv * 1.01, yy, f"{vv:,.0f}", va="center", fontsize=8)
    ax4.set_xlim(0, max(vals) * 1.18)

    handles = [Patch(facecolor=PALETTE[i] / 255.0, edgecolor="0.4", label=f"{i:02d} {classes[i-1]}")
               for i in range(1, len(classes) + 1)]
    handles.append(Patch(facecolor=PALETTE[0] / 255.0, edgecolor="0.4", label="00 unknown"))
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(a.out, dpi=95)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
