#!/usr/bin/env python3
"""Candidate building comparison: project id18/id40 footprints into three photos."""
import csv
import json
import os
import sys

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import colmap_io  # noqa: E402

MODEL = "/home/guo/data2/colmap_dense/colmap80_2048/sparse"
MANIFEST = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/photo_split_manifest.csv"
PHOTO = "/home/guo/data3/dji_data/溧水/倾斜摄影/小区"
OUT = os.path.join(REPO, "runs", "r4", "taskB")

CAND = {
    "A": {"name": "id18 south slab", "bbox": (-26.1, 328.9, 17.2, 349.2), "color": (0, 0, 255)},
    "B": {"name": "id40 north slab", "bbox": (-61.9, 382.4, -15.9, 404.4), "color": (255, 0, 0)},
}
PLAY = (-25.8, 366.2)


def main():
    m = colmap_io.ColmapModel.load(MODEL)
    flights = {r["filename"]: r["flight"] for r in
               csv.DictReader(open(MANIFEST, encoding="utf-8"))}
    views = ["DJI_20260730091240_0729.JPG", "DJI_20260730091225_0713.JPG",
             "DJI_20260730085940_0995.JPG"]
    panels = []
    rec = {"candidates": CAND, "playground": PLAY, "views": {}}
    for name in views:
        img = m.by_name[name]; cam = m.camera_for_image(img)
        im = cv2.imread(os.path.join(PHOTO, flights[name], name))
        s = 900.0 / cam["width"]
        im = cv2.resize(im, (900, int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        vis = im.copy()
        for key, c in CAND.items():
            x0, y0, x1, y1 = c["bbox"]
            # Roof outline only: ground footprints are occluded and misleading.
            poly = np.array([[x0, y0, -27], [x1, y0, -27], [x1, y1, -27],
                             [x0, y1, -27]], float)
            uv, z = m.project(img, poly)
            pts = (uv * (900.0 / cam["width"])).astype(np.int32)
            ok = (z > 0).all() and (pts.max() < 2000) and (pts.min() > -1000)
            if ok:
                cv2.polylines(vis, [pts.reshape(-1, 1, 2)], True, c["color"], 3)
                ctr = pts.mean(0).astype(int)
                label = f"{key}: {'south' if key == 'A' else 'north'} slab"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(vis, (ctr[0] - tw // 2 - 4, ctr[1] - th - 6),
                              (ctr[0] + tw // 2 + 4, ctr[1] + 4), (255, 255, 255), -1)
                cv2.putText(vis, label, (ctr[0] - tw // 2, ctr[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, c["color"], 2)
            rec["views"].setdefault(name, {})[key] = {
                "roof_uv": uv.round(1).tolist(), "roof_z": z.round(1).tolist()}
        ang = np.linspace(0, 2 * np.pi, 48)
        circle = np.stack([PLAY[0] + 22 * np.cos(ang), PLAY[1] + 22 * np.sin(ang),
                           np.full_like(ang, -108.0)], 1)
        puv, pz = m.project(img, circle)
        pu = (puv * (900.0 / cam["width"])).astype(np.int32)
        if (pz > 0).all() and pu.max() < 2000:
            cv2.polylines(vis, [pu.reshape(-1, 1, 2)], True, (0, 200, 0), 2)
            cv2.putText(vis, "playground", (int(pu[:, 0].mean()), int(pu[:, 1].min()) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 160, 0), 2)
        cv2.putText(vis, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(vis, "A=red (south slab)  B=blue (north slab)  green=playground",
                    (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        panels.append(vis)
    h = max(p.shape[0] for p in panels)
    panels = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0,
                                 cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in panels]
    out = np.hstack(panels)
    os.makedirs(OUT, exist_ok=True)
    cv2.imwrite(os.path.join(OUT, "candidate_buildings.jpg"), out,
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    json.dump(rec, open(os.path.join(OUT, "candidate_buildings.json"), "w"),
              ensure_ascii=False, indent=2)
    print("wrote", os.path.join(OUT, "candidate_buildings.jpg"), out.shape)
    for name, d in rec["views"].items():
        print(name, {k: v["roof_uv"] for k, v in d.items()})


if __name__ == "__main__":
    main()
