#!/usr/bin/env python3
"""Gate3 pilot: 30 FPS representative images + 4 audit frames, 2D segmentation only.

Outputs under paths.pilot_dir:
  gate3/{A,B}_02_frames_selected.csv
  gate2/01_scene_vocab.json
  seg/{A,B}/seg_*.npz + overlay.jpg
  seg/seg_summary.json
  pilot_30_summary.csv (30 rows + AVERAGE)
  pilot_compare_summary.csv (4 audit frames)
  compare/old_g*.jpg, new_g*.jpg, compare_g*.jpg, compare_grid.jpg
"""
import csv
import json
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config  # noqa: E402


def load_manifest(path):
    return {r["global_index"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}


def build_rows(cfg):
    fps = json.load(open(cfg["paths"]["fps_json"], encoding="utf-8"))
    man = load_manifest(cfg["paths"]["manifest"])
    rows = []
    for e in fps["sampled"]:
        gi = str(e["global_index"])
        r = dict(man[gi])
        r.update({"region": e["region"], "source": "fps30", "rank": e["rank"]})
        rows.append(r)
    for gi in cfg["gate3"]["pilot"]["compare_ids"]:
        r = dict(man[str(gi)])
        region = "A" if r.get("in_region_A") == "1" else "B"
        r.update({"region": region, "source": "compare", "rank": 0})
        rows.append(r)
    # dedupe by (source, region, gi)
    seen = set(); out = []
    for r in rows:
        k = (r["source"], r["region"], r["global_index"])
        if k in seen:
            continue
        seen.add(k); out.append(r)
    return out


def write_pilot_inputs(cfg, rows):
    pilot = cfg["paths"]["pilot_dir"]
    os.makedirs(os.path.join(pilot, "gate3"), exist_ok=True)
    os.makedirs(os.path.join(pilot, "gate2"), exist_ok=True)
    fields = ["region", "global_index", "filename", "flight", "split", "source", "rank"]
    for region in ("A", "B"):
        rr = [r for r in rows if r["region"] == region]
        p = os.path.join(pilot, "gate3", f"{region}_02_frames_selected.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(rr)
        print(f"pilot {region}: {len(rr)} rows -> {p}")
    shutil.copy2(cfg["paths"]["vocab"], os.path.join(pilot, "gate2", "01_scene_vocab.json"))


def run_segment(cfg):
    pilot = cfg["paths"]["pilot_dir"]
    env = os.environ.copy()
    env.update({
        "GATE_DIR": pilot,
        "VOCAB_PATH": os.path.join(pilot, "gate2", "01_scene_vocab.json"),
        "SEG_OUT": cfg["paths"]["pilot_seg"],
        "SEG_REGIONS": "A,B",
        "SEG_TILES": "2", "SEG_FULL": "1", "SEG_FINE_CROP": "1",
        "SEG_CHUNK": "3", "SEG_DTYPE": "fp16",
        "SEG_MAX_PER_CLASS": "15", "SEG_MAX_BOXES": "100",
        "PHOTO_ROOT": cfg["project"]["photo_root"],
        "HF_HOME": cfg["project"]["hf_home"],
        "SAM2_CFG": cfg["project"]["sam2_cfg"],
        "SAM2_CKPT": cfg["project"]["sam2_ckpt"],
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "GATE_CONFIG": cfg["_config_path"],
    })
    cmd = [sys.executable, os.path.join(cfg["project"]["repo_root"], "pipeline", "gate3_segment.py")]
    print("RUN", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cfg["project"]["repo_root"], env=env, check=True)


def ratio(bc, cid, n):
    return round(float(bc[cid]) / n * 100.0, 3)


def summarize(cfg, rows):
    pilot = cfg["paths"]["pilot_dir"]
    seg = cfg["paths"]["pilot_seg"]
    vocab = json.load(open(cfg["paths"]["vocab"], encoding="utf-8"))
    classes = [c["label"] for c in vocab["classes"]]
    cid = {c: i + 1 for i, c in enumerate(classes)}
    recs = []
    for r in rows:
        p = os.path.join(seg, r["region"], f"seg_{r['global_index']}.npz")
        if not os.path.exists(p):
            print("MISSING npz", p)
            continue
        lm = np.load(p)["label_map"]
        bc = np.bincount(lm.ravel(), minlength=len(classes) + 1)
        n = int(lm.size)
        rec = {
            "source": r["source"], "rank": r["rank"], "region": r["region"],
            "global_index": r["global_index"], "filename": r["filename"],
            "BG": ratio(bc, 0, n),
            "building_facade_concrete": ratio(bc, cid["building_facade_concrete"], n),
            "building_facade_glass": ratio(bc, cid["building_facade_glass"], n),
            "asphalt_road": ratio(bc, cid["asphalt_road"], n),
            "street_lamp": ratio(bc, cid["street_lamp"], n),
            "balcony_railing_metal": ratio(bc, cid["balcony_railing_metal"], n),
            "sidewalk_pavement": ratio(bc, cid["sidewalk_pavement"], n),
            "rooftop_structures": ratio(bc, cid["rooftop_structures"], n),
            "metal_total": round(sum(ratio(bc, cid[k], n) for k in
                                     ["rooftop_structures", "balcony_railing_metal",
                                      "metal_fence_railing", "construction_site_fence"]), 3),
        }
        recs.append(rec)

    cols = ["source", "rank", "region", "global_index", "filename", "BG",
            "building_facade_concrete", "metal_total", "building_facade_glass",
            "asphalt_road", "street_lamp", "balcony_railing_metal", "sidewalk_pavement",
            "rooftop_structures"]
    fps = [r for r in recs if r["source"] == "fps30"]
    cmp = [r for r in recs if r["source"] == "compare"]
    for name, rr in (("pilot_30_summary.csv", fps), ("pilot_compare_summary.csv", cmp)):
        p = os.path.join(pilot, name)
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(rr)
            if rr:
                avg = {"source": "AVERAGE", "rank": "", "region": "A+B", "global_index": "",
                       "filename": ""}
                for c in cols[5:]:
                    avg[c] = round(float(np.mean([x[c] for x in rr])), 3)
                w.writerow(avg)
        print("wrote", p, len(rr), "rows + average")

    # old/new compare images
    cdir = os.path.join(pilot, "compare")
    os.makedirs(cdir, exist_ok=True)
    old_root = os.path.join(cfg["project"]["stage1_sem"], "gate3_seg")
    try:
        font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 22)
    except Exception:
        font = ImageFont.load_default()
    panels = []
    for r in cmp:
        gi = r["global_index"]; region = r["region"]
        newp = os.path.join(seg, region, f"seg_{gi}_overlay.jpg")
        oldp = os.path.join(old_root, region, f"seg_{gi}_overlay.jpg")
        if not os.path.exists(newp):
            continue
        new = Image.open(newp).convert("RGB")
        old = Image.open(oldp).convert("RGB") if os.path.exists(oldp) else Image.new("RGB", new.size, (40, 40, 40))
        W = 1000
        new = new.resize((W, int(new.height * W / new.width)))
        old = old.resize((W, int(old.height * W / old.width)))
        H = max(new.height, old.height)
        canvas = Image.new("RGB", (W * 2, H + 34), (245, 245, 245))
        canvas.paste(old, (0, 34)); canvas.paste(new, (W, 34))
        d = ImageDraw.Draw(canvas)
        d.text((8, 6), f"OLD v1  g{gi} {region}", fill=(160, 30, 30), font=font)
        d.text((W + 8, 6), f"NEW v3.0  g{gi} {region}", fill=(20, 120, 40), font=font)
        cp = os.path.join(cdir, f"compare_g{gi}.jpg")
        canvas.save(cp, quality=88)
        shutil.copy2(newp, os.path.join(cdir, f"new_g{gi}.jpg"))
        panels.append((gi, region, canvas))
        print("compare", cp)
    if panels:
        cell_w = 900
        thumbs = []
        for gi, region, im in panels:
            th = im.resize((cell_w, int(im.height * cell_w / im.width)))
            thumbs.append((gi, region, th))
        cols_n = 2; rows_n = (len(thumbs) + 1) // 2
        cell_h = max(t.height for _, _, t in thumbs) + 28
        grid = Image.new("RGB", (cols_n * cell_w, rows_n * cell_h), (250, 250, 250))
        d = ImageDraw.Draw(grid)
        for k, (gi, region, t) in enumerate(thumbs):
            x = (k % cols_n) * cell_w; y = (k // cols_n) * cell_h
            grid.paste(t, (x, y + 28))
            d.text((x + 8, y + 4), f"g{gi} {region}", fill=(30, 30, 30), font=font)
        gp = os.path.join(cdir, "compare_grid.jpg")
        grid.save(gp, quality=88)
        print("wrote", gp)


def main():
    cfg = load_config()
    os.makedirs(cfg["paths"]["pilot_dir"], exist_ok=True)
    rows = build_rows(cfg)
    write_pilot_inputs(cfg, rows)
    if "--run" in sys.argv:
        run_segment(cfg)
    summarize(cfg, rows)


if __name__ == "__main__":
    main()
