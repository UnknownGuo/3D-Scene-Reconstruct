#!/usr/bin/env python3
"""Gate1 Step3 产出 — 03_match_graph.png + 连通性统计。
节点 = 相机（按 RTK 先验位置摆放），边 = DB 中 inlier>0 的像对（线宽~匹配数）。
pair_id 编码（COLMAP 通用）：pair_id = id1 * 2147483647 + id2。
"""
import argparse
import json
import os
import sqlite3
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

PAIR_K = 2147483647


def decode_pair(pid):
    id1 = (pid - 1) // PAIR_K
    id2 = pid - id1 * PAIR_K
    return id1, id2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    meta = collect("g1_match_graph", extra={"args": vars(args)})
    con = sqlite3.connect(args.db)
    names = {r[0]: r[1] for r in con.execute("select image_id, name from images")}
    pairs = con.execute("select pair_id, rows from matches where rows>0").fetchall()
    con.close()
    edges = []
    for pid, rows in pairs:
        a, b = decode_pair(pid)
        if a in names and b in names:
            edges.append((names[a], names[b], rows))
    # 连通分量
    adj = {}
    for a, b, _ in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    seen, comps = set(), []
    for n in adj:
        if n in seen:
            continue
        stack, comp = [n], []
        seen.add(n)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); stack.append(v)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    # 先验位置摆点
    import pickle
    prior = pickle.load(open("/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_建筑孪生v7/poses/prior_cams_all.pkl", "rb"))
    P = {e["file"].split("/")[-1]: np.array(e["C"]) for e in prior}
    fig, ax = plt.subplots(figsize=(16, 11), dpi=150)
    ax.set_facecolor("#f2efe9")
    wmax = max(r for _, _, r in edges) or 1
    for a, b, r in edges:
        if a in P and b in P:
            ax.plot([P[a][0], P[b][0]], [P[a][1], P[b][1]], color="#d15c1e",
                    lw=max(0.15, 1.2 * r / wmax), alpha=0.35, zorder=2)
    isol = [n for n in names if n not in adj and n in P]
    if isol:
        Pi = np.array([P[n] for n in isol])
        ax.scatter(Pi[:, 0], Pi[:, 1], s=6, c="#888888", label=f"孤立像 ({len(isol)})", zorder=3)
    big = comps[0] if comps else []
    Pb = np.array([P[n] for n in big if n in P])
    ax.scatter(Pb[:, 0], Pb[:, 1], s=5, c="#2a6e2a", label=f"最大连通分量 ({len(big)} 像)", zorder=4)
    ax.set_aspect("equal")
    ax.legend(fontsize=9)
    ax.set_title(f"{args.tag} 区匹配图：边=像对 inlier 匹配（线宽∝数量），共 {len(edges)} 对", fontsize=12)
    ax.set_xlabel("local x / m"); ax.set_ylabel("local y / m")
    out_png = os.path.join(args.out_dir, "03_match_graph.png")
    fig.savefig(out_png, bbox_inches="tight"); plt.close(fig)
    stats = {"n_images_db": len(names), "n_edges_matched": len(edges),
             "n_components": len(comps), "largest_component": len(big) if big else 0,
             "largest_ratio": round(len(big) / max(len(names), 1), 4),
             "isolated_images": len(isol),
             "top10_components": [len(c) for c in comps[:10]]}
    json.dump(stats, open(os.path.join(args.out_dir, "03_match_graph_stats.json"), "w"), ensure_ascii=False, indent=2)
    meta["stats"] = stats
    save(meta, os.path.join(args.out_dir, "run_meta_match_graph.json"))
    print("[match_graph]", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
