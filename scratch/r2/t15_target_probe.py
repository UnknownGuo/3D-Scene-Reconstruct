#!/usr/bin/env python3
"""T15 target probe: project the frozen target point into real frames.

Read-only.  Produces crops around the projected point, depth-map support and a
JSON evidence file.  It does not define the target truth; it only asks whether
the recorded point lands on a real surface in registered images.
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

TARGET = np.array([-25.8, 366.2, -71.2], float)
S = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
PHOTO = "/home/guo/data3/dji_data/溧水/倾斜摄影/小区"
POSES = f"{S}/gate3/poses_local.json"
WS = "/home/guo/data2/colmap_dense/target50_2048"


def read_depth(path):
    raw = open(path, "rb").read()
    i = 0
    parts = []
    while len(parts) < 3:
        j = raw.index(b"&", i)
        parts.append(int(raw[i:j])); i = j + 1
    w, h, c = parts
    return np.frombuffer(raw[i:], np.float32).reshape(h, w, c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="/home/guo/data2/colmap_dense/target_selected.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    poses = json.load(open(POSES))["A"]
    K = poses["K"]; wh = poses["wh"][0]
    by_name = {n: e for n, e in poses["frames"].items()}
    rows = list(csv.DictReader(open(a.frames, encoding="utf-8")))
    out = []
    for r in rows[:12]:
        name = r.get("name") or r.get("filename")
        e = by_name.get(name)
        if e is None:
            out.append({"image": name, "status": "no pose"})
            continue
        R = np.array(e["R_wc"]); C = np.array(e["C"])
        xc = R @ (TARGET - C)
        z = float(xc[2])
        u = float(K[0] * xc[0] / z + K[2]) if z > 1e-6 else None
        v = float(K[1] * xc[1] / z + K[3]) if z > 1e-6 else None
        rec = {"image": name, "global_index": int(e["global_index"]),
               "camera_C": [round(float(x), 2) for x in C],
               "target_z": round(z, 2),
               "target_uv_full": [round(u, 1), round(v, 1)] if u is not None else None,
               "in_frame": bool(u is not None and 0 <= u < wh and 0 <= v < 5460)}
        if not rec["in_frame"]:
            out.append(rec); continue
        src = os.path.join(PHOTO, name)
        img = cv2.imread(src)
        if img is None:
            rec["crop"] = None; out.append(rec); continue
        h0, w0 = img.shape[:2]
        us = u * w0 / wh; vs = v * h0 / 5460
        half = 420
        x0 = int(max(0, min(w0 - 1, us - half))); x1 = int(max(0, min(w0, us + half)))
        y0 = int(max(0, min(h0 - 1, vs - half))); y1 = int(max(0, min(h0, vs + half)))
        crop = img[y0:y1, x0:x1].copy()
        cv2.drawMarker(crop, (int(us - x0), int(vs - y0)), (0, 0, 255),
                       cv2.MARKER_CROSS, 26, 2)
        cp = os.path.join(a.out, f"target_{e['global_index']}.jpg")
        cv2.imwrite(cp, crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        rec["crop"] = cp
        rec["crop_xyxy_full"] = [x0, y0, x1, y1]
        # Depth-map support at the same pixel (2048-wide workspace).
        dp = os.path.join(WS, "stereo", "depth_maps", name + ".geometric.bin")
        if os.path.exists(dp):
            d = read_depth(dp)[..., 0]
            du = int(round(u * d.shape[1] / wh)); dv = int(round(v * d.shape[0] / 5460))
            if 0 <= du < d.shape[1] and 0 <= dv < d.shape[0]:
                win = d[max(0, dv - 3):dv + 4, max(0, du - 3):du + 4]
                win = win[np.isfinite(win)]
                rec["depth_px"] = [du, dv]
                rec["depth_window_median"] = round(float(np.median(win)), 3) if len(win) else None
                rec["depth_at_px"] = round(float(d[dv, du]), 3)
                dist = float(np.linalg.norm(TARGET - C))
                rec["camera_target_distance"] = round(dist, 3)
                rec["depth_diff_vs_distance"] = round(
                    float(rec["depth_window_median"] - z), 3) if rec["depth_window_median"] else None
        out.append(rec)
    json.dump({"target": TARGET.tolist(), "poses": POSES, "workspace": WS,
               "frames": out}, open(os.path.join(a.out, "target_probe.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps({"frames": len(out),
                      "in_frame": sum(1 for r in out if r.get("in_frame")),
                      "with_depth": sum(1 for r in out if "depth_window_median" in r),
                      "out": a.out}, indent=1))


if __name__ == "__main__":
    main()
