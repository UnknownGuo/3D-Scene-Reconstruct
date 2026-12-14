#!/usr/bin/env python3
"""Top-view candidate map with A/B footprints, playground and camera positions."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import colmap_io  # noqa: E402

OUT = os.path.join(REPO, "runs", "r4", "T15_target_localization")
MODEL = "/home/guo/data2/colmap_dense/colmap80_2048/sparse"
A = (-26.1, 328.9, 17.2, 349.2)
B = (-61.9, 382.4, -15.9, 404.4)
PLAY = (-25.8, 366.2)
CAMS = {
    "0995 seed (south)": ("DJI_20260730085940_0995.JPG", "tab:green"),
    "0713 (north-east)": ("DJI_20260730091225_0713.JPG", "tab:orange"),
    "0330 (roof)": ("DJI_20260730090538_0330.JPG", "tab:purple"),
    "0729 (nadir)": ("DJI_20260730091240_0729.JPG", "tab:brown"),
}


def rect(ax, b, color, label):
    x0, y0, x1, y1 = b
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=2.5))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, label, color=color, ha="center",
            va="center", fontsize=13, weight="bold",
            bbox=dict(fc="white", ec=color, alpha=0.85))


def main():
    os.makedirs(OUT, exist_ok=True)
    m = colmap_io.ColmapModel.load(MODEL)
    fig, ax = plt.subplots(figsize=(9, 9))
    rect(ax, A, "red", "A\nsouth slab\n(id18)")
    rect(ax, B, "blue", "B\nnorth slab\n(id40)")
    ax.add_patch(plt.Circle(PLAY, 22, fill=False, ec="green", lw=2, ls="--"))
    ax.text(PLAY[0], PLAY[1], "playground", color="green", ha="center", va="center",
            fontsize=11, weight="bold")
    for label, (name, color) in CAMS.items():
        img = m.by_name[name]
        _, _, C = m.pose(img)
        ax.plot(C[0], C[1], marker="^", ms=10, color=color)
        ax.annotate(label, (C[0], C[1]), textcoords="offset points", xytext=(6, -12),
                    fontsize=8, color=color)
        ax.plot([C[0], PLAY[0]], [C[1], PLAY[1]], color=color, lw=0.7, alpha=0.35)
    ax.annotate("N", xy=(0.95, 0.95), xytext=(0.95, 0.85), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="k", lw=2), ha="center", fontsize=12)
    ax.set_xlim(-110, 70); ax.set_ylim(200, 450)
    ax.set_aspect("equal"); ax.grid(alpha=0.25)
    ax.set_xlabel("local x (m)"); ax.set_ylabel("local y (m)")
    ax.set_title("g995 target candidates: A (south slab) vs B (north slab)")
    p = os.path.join(OUT, "candidate_map.png")
    fig.tight_layout(); fig.savefig(p, dpi=160)
    print(p)


if __name__ == "__main__":
    main()
