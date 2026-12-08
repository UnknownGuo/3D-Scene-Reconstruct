#!/usr/bin/env python3
"""Layer renderer: independently re-read final .npz and render parent/part/label layers."""
import csv
import json
import os

import cv2
import numpy as np

PALETTE = np.array([
    [0, 0, 0], [180, 180, 185], [120, 190, 235], [235, 180, 120],
    [110, 110, 115], [70, 70, 74], [200, 200, 205], [160, 150, 140],
    [60, 140, 60], [80, 170, 80], [110, 200, 110], [150, 130, 90],
    [130, 110, 80], [60, 110, 200], [220, 60, 60], [250, 210, 60],
    [240, 150, 40], [180, 120, 90], [140, 230, 140], [230, 120, 190],
    [120, 220, 220], [190, 190, 60]], np.uint8)
NAMES = {1: "building_facade_concrete", 2: "building_facade_glass", 3: "balcony_railing_metal",
         4: "asphalt_road", 5: "rooftop_structures", 6: "sidewalk_pavement",
         7: "tree_canopy", 8: "shrub_hedge", 9: "grass_lawn", 10: "farmland_plot",
         11: "bare_soil_land", 12: "water_pond", 13: "car", 14: "street_lamp",
         15: "traffic_utility_pole", 16: "brick_compound_wall", 17: "metal_fence_railing",
         18: "construction_site_fence", 19: "pedestrian_bridge", 20: "sports_court"}


def overlay(image_rgb, cls_map, alpha=0.45):
    h, w = cls_map.shape
    img = cv2.resize(image_rgb, (w, h), interpolation=cv2.INTER_AREA).copy()
    m = cls_map > 0
    if m.any():
        img[m] = (alpha * PALETTE[cls_map[m]].astype(np.float32)
                  + (1 - alpha) * img[m].astype(np.float32)).astype(np.uint8)
    return img


def counts(cls_map):
    bc = np.bincount(cls_map.ravel(), minlength=21)
    return {NAMES.get(i, str(i)): int(bc[i]) for i in range(1, 21) if bc[i] > 0}


def render(npz_path, image_rgb, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    z = np.load(npz_path)
    need = ["parent_class_map", "parent_conf_map", "part_class_map", "part_conf_map",
            "parent_instance_map", "part_parent_instance_map", "label_map", "label_conf_map"]
    for k in need:
        assert k in z.files, f"missing {k} in {npz_path}"
    p = z["parent_class_map"]; q = z["part_class_map"]; lab = z["label_map"]
    cv2.imwrite(os.path.join(out_dir, f"{tag}_parent.jpg"),
                cv2.cvtColor(overlay(image_rgb, p), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(os.path.join(out_dir, f"{tag}_part.jpg"),
                cv2.cvtColor(overlay(image_rgb, q), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(os.path.join(out_dir, f"{tag}_label.jpg"),
                cv2.cvtColor(overlay(image_rgb, lab), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    cp = counts(p); cq = counts(q); cl = counts(lab)
    with open(os.path.join(out_dir, f"{tag}_counts.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["layer", "class", "pixels"])
        for layer, cc in (("parent", cp), ("part", cq), ("label", cl)):
            for k, v in cc.items():
                w.writerow([layer, k, v])
    # independent check: re-read the CSV and compare per class with np.bincount of the npz
    recount = {}
    for row in csv.DictReader(open(os.path.join(out_dir, f"{tag}_counts.csv"))):
        recount.setdefault(row["layer"], {})[row["class"]] = int(row["pixels"])
    for layer, arr in (("parent", p), ("part", q), ("label", lab)):
        bc = np.bincount(arr.ravel(), minlength=21)
        expected = {NAMES[i]: int(bc[i]) for i in range(1, 21) if bc[i] > 0}
        assert recount.get(layer, {}) == expected, (layer, recount.get(layer), expected)
    meta = {"npz": npz_path, "parent_counts": cp, "part_counts": cq, "label_counts": cl,
            "parent_bg": int((p == 0).sum()), "part_bg": int((q == 0).sum()),
            "label_bg": int((lab == 0).sum())}
    json.dump(meta, open(os.path.join(out_dir, f"{tag}_counts.json"), "w"),
              ensure_ascii=False, indent=2)
    return meta
