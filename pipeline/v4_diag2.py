#!/usr/bin/env python3
"""Re-run only g1673/g3101 for local ROI diagnostics; does not write npz."""
import csv
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config
from adapters.grounding_sam2 import GroundingSam2Adapter
from hierarchy_v4 import load_v4, run_parent_layer, run_part_layer
from v4_smoke import load_rgb, diag_roi

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
V = os.path.join(S, "pilot_v4")
VOCAB = os.path.join(REPO, "configs", "01_scene_vocab_v4.json")


def main():
    cfg = load_config()
    _, _, parents, parts = load_v4(VOCAB)
    adapter = GroundingSam2Adapter(cfg)
    man = {r["global_index"]: r for r in csv.DictReader(
        open(os.path.join(S, "photo_split_manifest.csv"), encoding="utf-8"))}
    old = json.load(open(os.path.join(V, "v4_local_diagnostics.json"), encoding="utf-8"))
    for gi in ("1673", "3101"):
        spec = old["frames"][gi]
        m = man[gi]
        path = os.path.join(cfg["project"]["photo_root"], m["flight"], m["filename"])
        img2048, _ = load_rgb(path, 2048)
        bgr8 = cv2.imread(path)
        img8k = cv2.cvtColor(bgr8, cv2.COLOR_BGR2RGB)
        pm = run_parent_layer(img2048, adapter, parents, cfg["gate3"]["segment"],
                              model_size=1024, image8k=img8k, recheck_budget=1)
        qm = run_part_layer(img8k, pm, adapter, parts, cfg["gate3"]["segment"], model_size=1024)
        spec["status"] = "run"
        spec["result"] = diag_roi(spec["roi_norm"], pm, qm, pm["candidates"], qm["candidates"])
        print("DIAG", gi, json.dumps({"roi_px": spec["result"]["roi_px"],
              "parent": spec["result"]["parent_winner_pixels"],
              "part": spec["result"]["part_winner_pixels"],
              "label": spec["result"]["label_winner_pixels"]}, ensure_ascii=False), flush=True)
    json.dump(old, open(os.path.join(V, "v4_local_diagnostics_34.json"), "w"),
              ensure_ascii=False, indent=2)
    print("DIAG_DONE")


if __name__ == "__main__":
    main()
