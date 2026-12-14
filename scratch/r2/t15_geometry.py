#!/usr/bin/env python3
"""T15 numbers: target projection, depth support and nearest mesh surface."""
import csv
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import colmap_io  # noqa: E402
import mesh_io  # noqa: E402
import open3d as o3d

TARGET = np.array([-25.8, 366.2, -71.2])
MODEL = "/home/guo/data2/colmap_dense/target50_2048/sparse"
POSES = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/gate3/poses_local.json"
WS = "/home/guo/data2/colmap_dense/target50_2048"
RUN = os.path.join(REPO, "runs", "20261214_r3")
OUT = os.path.join(RUN, "T15")
FRAMES = "/home/guo/data2/colmap_dense/target_selected.csv"


def read_depth(path):
    raw = open(path, "rb").read()
    i = 0; parts = []
    while len(parts) < 3:
        j = raw.index(b"&", i); parts.append(int(raw[i:j])); i = j + 1
    w, h, c = parts
    return np.frombuffer(raw[i:], np.float32).reshape(h, w, c)


def main():
    os.makedirs(OUT, exist_ok=True)
    m = colmap_io.ColmapModel.load(MODEL)
    mesh = mesh_io.load_mesh(os.path.join(WS, "meshed-poisson.ply"), allow_degenerate=True)
    V = np.asarray(mesh["vertices"]); F = np.asarray(mesh["faces"])
    lo = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    F = F[lo > 1e-12]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    nearest = scene.compute_closest_points(o3d.core.Tensor(TARGET[None].astype(np.float32)))["points"].numpy()[0]
    C = V[F].mean(1)
    d = np.linalg.norm(C - TARGET, axis=1)
    order = np.argsort(d)
    rec = {
        "target_colmap": TARGET.tolist(),
        "mesh": os.path.join(WS, "meshed-poisson.ply"),
        "mesh_faces": int(len(F)),
        "nearest_centroids": [
            {"face": int(np.flatnonzero(lo > 1e-12)[i]), "dist_m": round(float(d[i]), 2),
             "centroid": [round(float(x), 2) for x in C[i]]} for i in order[:5]],
        "nearest_dist_m": round(float(np.linalg.norm(nearest - TARGET)), 4),
        "frames": [],
    }
    rows = list(csv.DictReader(open(FRAMES)))
    if len(rows) != 50 or len({r["name"] for r in rows}) != 50:
        raise ValueError("expected 50 unique target50 references")
    for r in rows:
        name = r["name"]
        img = m.by_name.get(name)
        if img is None:
            raise ValueError(f"missing pose: {name}")
        cam = m.camera_for_image(img)
        uv, z = m.project(img, TARGET[None, :])
        u, vv = float(uv[0, 0]), float(uv[0, 1])
        inside = 0 <= u < cam["width"] and 0 <= vv < cam["height"] and z[0] > 0
        item = {"image": name, "z_m": round(float(z[0]), 2),
                "uv": [round(u, 1), round(vv, 1)],
                "camera_wh": [cam["width"], cam["height"]], "in_frame": bool(inside)}
        dp = os.path.join(WS, "stereo", "depth_maps", name + ".geometric.bin")
        if inside:
            dmap = read_depth(dp)[..., 0]
            du = int(round(u * dmap.shape[1] / cam["width"]))
            dv = int(round(vv * dmap.shape[0] / cam["height"]))
            du = min(max(du, 0), dmap.shape[1] - 1); dv = min(max(dv, 0), dmap.shape[0] - 1)
            win = dmap[max(0, dv - 5):dv + 6, max(0, du - 5):du + 6]
            win = win[np.isfinite(win) & (win > 0)]
            item["depth_median_m"] = round(float(np.median(win)), 2) if len(win) else None
            item["depth_valid_px"] = int(len(win))
            item["depth_diff_vs_target_z_m"] = (
                round(float(np.median(win) - z[0]), 2) if len(win) else None)
        rec["frames"].append(item)
    good = [f for f in rec["frames"] if f["in_frame"]]
    rec["valid_windows"] = sum(bool(f.get("depth_valid_px")) for f in good)
    rec["in_frame_ratio"] = f"{len(good)}/{len(rec['frames'])}"
    rec["depth_diff_abs_median_m"] = (
        round(float(np.median([abs(f["depth_diff_vs_target_z_m"]) for f in good
                               if f.get("depth_diff_vs_target_z_m") is not None])), 2)
        if any(f.get("depth_diff_vs_target_z_m") is not None for f in good) else None)
    json.dump(rec, open(os.path.join(OUT, "target_geometry.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps({k: rec[k] for k in ("in_frame_ratio", "valid_windows", "nearest_dist_m",
                                          "depth_diff_abs_median_m")}, indent=1))


if __name__ == "__main__":
    main()
