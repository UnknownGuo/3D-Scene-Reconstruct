#!/usr/bin/env python3
"""T14 charts from the inventory CSVs (depth validity and normal consistency)."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    "runs", "r4", "T14_inventory")
WS = ["target50_2048", "colmap80_2048", "cluster_0859_2048"]


def main():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, ws in zip(axes, WS):
        p = os.path.join(ROOT, ws, "depth_inventory.csv")
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        vals = [float(r["depth_valid_fraction"]) for r in rows if r["ok"] == "1"]
        vals.sort()
        ax.plot(np.arange(len(vals)), vals, lw=1.2)
        ax.set_title(f"{ws}\n{len(rows)} files, {len(vals)} usable, median={np.median(vals):.3f}")
        ax.set_xlabel("image (sorted)")
        ax.set_ylabel("valid depth fraction")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(ROOT, "T14_depth_validity.png")
    fig.savefig(out, dpi=130)
    print(out)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, ws in zip(axes, WS):
        p = os.path.join(ROOT, ws, "depth_inventory.csv")
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        p50 = [float(r["normal_len_p50"]) for r in rows
               if r["ok"] == "1" and r["normal_len_p50"]]
        gt = [float(r["normal_len_gt_0_9_fraction"]) for r in rows
              if r["ok"] == "1" and r["normal_len_gt_0_9_fraction"]]
        ax.hist(p50, bins=20, alpha=0.7, label="normal |n| p50")
        ax.hist(gt, bins=20, alpha=0.5, label="fraction |n|>0.9")
        ax.set_title(ws)
        ax.set_xlabel("value")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(ROOT, "T14_normals.png")
    fig.savefig(out, dpi=130)
    print(out)

    summary = {}
    for ws in WS:
        m = json.load(open(os.path.join(ROOT, ws, "fusion_manifest.json"), encoding="utf-8"))
        summary[ws] = {k: m.get(k) for k in
                       ("depth_files", "normal_files", "paired_ok", "failed",
                        "depth_valid_fraction_min", "depth_valid_fraction_median",
                        "normal_len_gt_0_9_median", "verdict")}
    json.dump(summary, open(os.path.join(ROOT, "T14_summary.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
