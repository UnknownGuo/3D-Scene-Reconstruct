import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import Rectangle
from scipy.spatial import cKDTree

PTS = "/home/guo/data/南航读博/19.code/3D-Scene-Construct/reports/pilot_miniA_3d/ablation_roofgate/gate4/rt_check/points.json"
OUT = "/home/guo/data/南航读博/19.code/3D-Scene-Construct/reports/pilot_miniA_3d/ablation_roofgate/gate4/rt_check/layout.png"
OBJ = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/pilot_miniA_3d/terra/MINIA/MINIA.obj"

d = json.load(open(PTS))
pts = d["points"]
bx0, bx1, by0, by1 = d["footprint"]

V = []
for line in open(OBJ, errors="ignore"):
    if line[:2] == "v ":
        a = line.split()
        V.append((float(a[1]), float(a[2]), float(a[3])))
V = np.asarray(V)
sub = V[np.random.default_rng(0).choice(len(V), size=min(120000, len(V)), replace=False)]

fig = plt.figure(figsize=(19, 8.4))
ax1 = fig.add_subplot(1, 2, 1)
ax2 = fig.add_subplot(1, 2, 2, projection="3d")
ax1.scatter(sub[:, 0], sub[:, 1], s=0.25, c="0.85", linewidths=0, zorder=1)
ax1.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec="k", lw=2, zorder=2))
offs = {"Rx_LoS_1": (8, -14), "Rx_LoS_2": (8, -14), "Rx_LoS_3": (8, -14),
        "Rx_NLoS_1": (8, 6), "Rx_NLoS_2": (8, 6), "Rx_NLoS_3": (-70, 6),
        "Rx_low_15": (-62, 10), "Rx_low_30": (-62, -16),
        "Tx_high": (8, 6), "Tx_mid": (8, -14)}
for p in pts:
    tx = p["name"].startswith("Tx")
    ax1.scatter(p["x"], p["y"], s=150 if tx else 95, c="#d62728" if tx else "#1565c0",
                marker="^" if tx else "o", edgecolors="w", linewidths=1.2, zorder=6)
    ax1.annotate(p["name"], (p["x"], p["y"]), textcoords="offset points",
                 xytext=offs.get(p["name"], (8, 6)), fontsize=11, zorder=7,
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.75))
ax1.set_aspect("equal")
ax1.set_xlabel("x [m]", fontsize=11)
ax1.set_ylabel("y [m]", fontsize=11)
ax1.set_title(f"top view — building footprint {bx1-bx0:.1f} x {by1-by0:.1f} m (black box)", fontsize=13)
ax1.grid(alpha=0.25, lw=0.5)

ax2.scatter(sub[:, 0], sub[:, 1], sub[:, 2], s=0.25, c=sub[:, 2], cmap="Greys", alpha=0.45, linewidths=0)
for p in pts:
    tx = p["name"].startswith("Tx")
    ax2.scatter([p["x"]], [p["y"]], [p["z"]], s=90, c="#d62728" if tx else "#1565c0",
                marker="^" if tx else "o", edgecolors="w", linewidths=1.0, depthshade=False)
    ax2.text(p["x"], p["y"], p["z"] + 1.5, " " + p["name"], fontsize=9)
ax2.view_init(elev=18, azim=-108)
ax2.set_xlabel("x [m]", fontsize=11)
ax2.set_ylabel("y [m]", fontsize=11)
ax2.set_zlabel("z [m]", fontsize=11)
ax2.set_title("oblique view — Tx above roof, Rx at +1.5 m / +15 m / +30 m", fontsize=13)
fig.tight_layout()
fig.savefig(OUT, dpi=110)
print("wrote", OUT)
for p in pts:
    print(f'{p["name"]:10s} x={p["x"]:7.2f} y={p["y"]:7.2f} z={p["z"]:8.2f} '
          f'z_rel_terrain={p["z_rel_terrain"]:+6.1f} clear={p["clearance_m"]:5.2f} d_b={p["dist_to_building_m"]:4.1f}')
