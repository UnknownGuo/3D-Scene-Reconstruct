#!/usr/bin/env python3
"""Render read-only 2D audit sheets for the mini-A final label maps.

Inputs : pilot_miniA_3d/seg/miniA/seg_{gi}.npz + original JPG
Outputs: pilot_miniA_3d/audit_2d/{full,crops,csv}
No model inference, no 3D vote, no parameter change, no overwrite of source data.
"""
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
PILOT = f"{BASE}/pilot_miniA_3d"
SEG = f"{PILOT}/seg/miniA"
OUT = f"{PILOT}/audit_2d"
MANIFEST = f"{BASE}/photo_split_manifest.csv"
PHOTO_ROOT = "/home/guo/data3/dji_data/溧水/倾斜摄影/小区"
FRAMES_CSV = f"{PILOT}/miniA_frames.csv"
VOCAB = f"{PILOT}/gate/gate2/01_scene_vocab.json"

FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

# gate3_vote.py PALETTE is authoritative. Index = class_id. 0 = unknown.
PALETTE = np.array([
    [0, 0, 0], [180, 180, 185], [120, 190, 235], [235, 180, 120],
    [110, 110, 115], [70, 70, 74], [200, 200, 205], [160, 150, 140],
    [60, 140, 60], [80, 170, 80], [110, 200, 110], [150, 130, 90],
    [130, 110, 80], [60, 110, 200], [220, 60, 60], [250, 210, 60],
    [240, 150, 40], [180, 120, 90], [140, 230, 140], [230, 120, 190],
    [120, 220, 220], [190, 190, 60]], np.uint8)

VOCAB_JSON = json.load(open(VOCAB, encoding="utf-8"))
CLASS_SPEC = {int(c["class_id"]): c for c in VOCAB_JSON["classes"]}
CLASSES = [c["label"] for c in sorted(VOCAB_JSON["classes"], key=lambda c: int(c["class_id"]))]
NAMES = {i + 1: name for i, name in enumerate(CLASSES)}

FRAME_META = {r["global_index"]: r for r in csv.DictReader(open(FRAMES_CSV, encoding="utf-8"))}
MANIFEST_MAP = {r["global_index"]: r for r in csv.DictReader(open(MANIFEST, encoding="utf-8"))}

# Suspect / control regions. bbox is in 2048x1365 final-label coordinates.
REGIONS = {
    "2813": [
        dict(tag="pole_roof_edge", cls=15, bbox=(1733, 619, 1900, 1365),
             ids=[1621], note="class 15 条带：目标楼西端/屋面边缘"),
        dict(tag="cars_parking", cls=13, bbox=(739, 427, 990, 638),
             ids=[1605, 1606, 1607, 1608, 1609, 1610, 1611],
             note="class 13 车辆簇（正对照）"),
    ],
    "2042": [
        dict(tag="pole_facade", cls=15, bbox=(560, 0, 879, 671),
             ids=[1236], note="class 15 最大条带：建筑立面"),
        dict(tag="pole_curb", cls=15, bbox=(1168, 621, 1194, 1365),
             ids=[1237, 1239], note="class 15 右侧窄条：路缘/铺装边线"),
    ],
    "1734": [
        dict(tag="pole_tiny", cls=15, bbox=(1345, 934, 1369, 972),
             ids=[611], note="class 15 唯一小实例：设备/白杆，待框确认"),
    ],
    "1331": [
        dict(tag="bridge_lower", cls=19, bbox=(837, 609, 1902, 816),
             ids=[2515], note="class 19 下横带：屋面/檐口"),
        dict(tag="bridge_upper", cls=19, bbox=(1218, 299, 2048, 613),
             ids=[2472], note="class 19 上横带：屋面/顶棚"),
    ],
    "1408": [
        dict(tag="cars", cls=13, bbox=(1055, 800, 1183, 1005),
             ids=[1297, 1298, 1299], note="class 13 三辆清晰车辆（正对照）"),
        dict(tag="pole_roof_railing", cls=15, bbox=(182, 787, 210, 1262),
             ids=[1301], note="class 15 竖向窄条：屋面栏杆/女儿墙"),
    ],
}
ALL_FRAMES = ["2813", "2042", "1734", "1331", "1408"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fnt(size, bold=False):
    return ImageFont.truetype(FB if bold else FR, size, index=0)


def load_rgb2048(path):
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(path)
    bgr = cv2.resize(bgr, (2048, 1365), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def overlay(img, lm, alpha=0.45):
    out = img.copy()
    m = lm > 0
    c = PALETTE[lm[m]].astype(np.float32)
    out[m] = (alpha * c + (1.0 - alpha) * img[m].astype(np.float32)).astype(np.uint8)
    return out


def label_rgb(lm):
    return PALETTE[lm]


def color_text(cid):
    r, g, b = [int(v) for v in PALETTE[cid]]
    return f"#{r:02X}{g:02X}{b:02X}"


def fit_paste(canvas, arr, panel):
    """Fit PIL image arr into panel=(x,y,w,h); return (ox,oy,scale)."""
    px, py, pw, ph = panel
    iw, ih = arr.size
    s = min(pw / iw, ph / ih)
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    ox, oy = px + (pw - nw) // 2, py + (ph - nh) // 2
    canvas.paste(arr.resize((nw, nh), Image.LANCZOS), (ox, oy))
    return ox, oy, s


def draw_box(draw, origin, crop_box, canvas_box, text, font, canvas_w):
    """Draw the final-label region box in a scaled crop panel."""
    ox, oy, s = origin
    x0, y0, x1, y1 = crop_box
    cx0 = int(ox + (x0 - canvas_box[0]) * s)
    cy0 = int(oy + (y0 - canvas_box[1]) * s)
    cx1 = int(ox + (x1 - canvas_box[0]) * s)
    cy1 = int(oy + (y1 - canvas_box[1]) * s)
    draw.rectangle([cx0, cy0, cx1, cy1], outline=(255, 0, 0), width=5)
    draw.rectangle([cx0, cy0, cx1, cy1], outline=(255, 255, 255), width=1)
    tw = draw.textlength(text, font=font)
    tx = max(2, min(cx0, canvas_w - tw - 14))
    ty = cy0 - 28
    if ty < 2:
        ty = cy0 + 4
    draw.rectangle([tx - 2, ty - 2, tx + tw + 12, ty + 26], fill=(200, 0, 0), outline=(255, 255, 255))
    draw.text((tx + 5, ty + 2), text, font=font, fill=(255, 255, 255))


def comp_rows(lm, im, cf):
    """One row per 8-connected component of each final class."""
    rows = []
    for cid in sorted(int(v) for v in np.unique(lm) if v > 0):
        m = (lm == cid).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        for k in range(1, n):
            x, y, w, h, area = [int(v) for v in stats[k]]
            if area <= 0:
                continue
            comp_mask = lab[y:y + h, x:x + w] == k
            im_c = im[y:y + h, x:x + w]
            cf_c = cf[y:y + h, x:x + w]
            iids = [int(v) for v in np.unique(im_c[comp_mask]) if v > 0]
            vals = cf_c[comp_mask].astype(np.float32)
            rows.append(dict(
                class_id=int(cid), class_name=NAMES[int(cid)],
                component_index=int(k), pixels=area,
                bbox=(x, y, x + w, y + h),
                instance_ids=iids, n_instances_in_component=len(iids),
                mean_conf=float(vals.mean()), min_conf=float(vals.min()), max_conf=float(vals.max()),
            ))
    return rows


def inst_rows_from_comps(comps):
    """Group connected components by parent_instance_map instance ID.

    A split instance appears in >1 component; a merged component carries >1 ID.
    Both cases are preserved and reported, not silently collapsed.
    """
    groups = {}
    for r in comps:
        for iid in r["instance_ids"]:
            groups.setdefault(iid, []).append(r)
    rows = []
    for iid in sorted(groups):
        rs = groups[iid]
        cids = sorted({r["class_id"] for r in rs})
        cid = cids[0]
        x0 = min(r["bbox"][0] for r in rs)
        y0 = min(r["bbox"][1] for r in rs)
        x1 = max(r["bbox"][2] for r in rs)
        y1 = max(r["bbox"][3] for r in rs)
        pix = sum(r["pixels"] for r in rs)
        mean_conf = sum(r["mean_conf"] * r["pixels"] for r in rs) / max(pix, 1)
        rows.append(dict(
            instance_id=int(iid), class_id=int(cid), class_name=NAMES[int(cid)],
            pixels=int(pix), bbox=(x0, y0, x1, y1), mean_conf=float(mean_conf),
            n_components=len(rs), components=rs, multi_class=(len(cids) > 1),
        ))
    return rows


def verify_from_comps(comps):
    groups = {}
    for r in comps:
        for iid in r["instance_ids"]:
            groups.setdefault(iid, []).append(r)
    splits = [(iid, len(rs)) for iid, rs in groups.items() if len(rs) != 1]
    merges = [(r["class_id"], r["component_index"], r["instance_ids"])
              for r in comps if len(r["instance_ids"]) != 1]
    return dict(n_instances=len(groups), n_components=len(comps),
                n_instance_splits=len(splits), n_component_merges=len(merges),
                split_examples=splits[:10], merge_examples=merges[:10])


def render_full(gi, img, lm, row, outdir):
    W, H = 2600, 1100
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    title = f"g{gi} · {row['filename']}"
    d.text((30, 18), title, font=fnt(32, True), fill=(15, 15, 15))
    sub = (f"az {float(row['azimuth']):.2f}° · angle {float(row['angle']):.2f} · "
           f"dist {float(row['distance']):.2f} m · sharpness {float(row['sharpness']):.1f} · 2048×1365")
    d.text((30, 62), sub, font=fnt(19), fill=(60, 60, 60))
    note = (f"label_map ← seg/miniA/seg_{gi}.npz · 未重跑模型/投票 · "
            f"本页不画框；裁剪页的框=最终标签区域框（非 GDINO 框） · area_cap 状态=不可追溯")
    d.text((30, 90), note, font=fnt(18), fill=(120, 60, 20))

    ov = overlay(img, lm)
    p1 = (30, 130, 1120, 747)
    p2 = (1190, 130, 1120, 747)
    fit_paste(sheet, Image.fromarray(img), p1)
    fit_paste(sheet, Image.fromarray(ov), p2)
    d.text((30, 884), "原图（2048×1365，等比缩放）", font=fnt(19, True), fill=(20, 20, 20))
    d.text((1190, 884), "最终 2D 语义叠图（gate3_vote 调色板，alpha=0.45；unknown 保留原图）",
           font=fnt(19, True), fill=(20, 20, 20))

    # class share sidebar
    cnt = Counter(int(v) for v in lm.ravel())
    total = lm.size
    items = [(cid, n) for cid, n in cnt.items() if cid > 0]
    items.sort(key=lambda t: -t[1])
    sx, sy = 2335, 130
    d.text((sx, sy), "类别占比 Top 9 + unknown", font=fnt(17, True), fill=(20, 20, 20))
    yy = sy + 36
    for cid, n in items[:9]:
        c = tuple(int(v) for v in PALETTE[cid])
        d.rectangle([sx, yy + 3, sx + 18, yy + 21], fill=c, outline=(120, 120, 120))
        txt = f"{cid:02d} {NAMES[cid]}"
        d.text((sx + 26, yy), txt, font=fnt(15), fill=(20, 20, 20))
        d.text((sx + 26, yy + 19), f"{100.0 * n / total:.2f}%  {n:,} px", font=fnt(14), fill=(80, 80, 80))
        yy += 47
    if 0 in cnt:
        d.rectangle([sx, yy + 3, sx + 18, yy + 21], fill=(0, 0, 0), outline=(120, 120, 120))
        d.text((sx + 26, yy), "00 unknown", font=fnt(15), fill=(20, 20, 20))
        d.text((sx + 26, yy + 19), f"{100.0 * cnt[0] / total:.2f}%  {cnt[0]:,} px", font=fnt(14), fill=(80, 80, 80))

    # legend of all present classes
    ly = 955
    d.text((30, ly - 28), "本帧出现的类别（颜色=gate3_vote PALETTE）", font=fnt(18, True), fill=(20, 20, 20))
    present = [cid for cid, _ in items]
    per_row = 9
    for i, cid in enumerate(present):
        col, r = i % per_row, i // per_row
        x = 30 + col * 285
        y = ly + r * 30
        d.rectangle([x, y + 4, x + 16, y + 20], fill=tuple(int(v) for v in PALETTE[cid]), outline=(120, 120, 120))
        d.text((x + 24, y), f"{cid:02d} {NAMES[cid]}", font=fnt(15), fill=(30, 30, 30))
    d.text((30, 1045), "说明：本图为只读审计渲染；裁剪页所有框均为最终标签区域框，不是 GroundingDINO 候选框。",
           font=fnt(16), fill=(90, 90, 90))

    fn = f"{outdir}/full/g{gi}_full_compare.jpg"
    sheet.save(fn, "JPEG", quality=91, optimize=True)
    Image.fromarray(img).save(f"{outdir}/full/g{gi}_original.jpg", "JPEG", quality=90, optimize=True)
    Image.fromarray(ov).save(f"{outdir}/full/g{gi}_overlay.jpg", "JPEG", quality=90, optimize=True)
    return fn


def render_crops(gi, img, lm, regions, outdir):
    rows = []
    for reg in regions:
        x0, y0, x1, y1 = reg["bbox"]
        pad = max(60, int(0.15 * max(x1 - x0, y1 - y0)))
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1, cy1 = min(2048, x1 + pad), min(1365, y1 + pad)
        crop = img[cy0:cy1, cx0:cx1]
        lab = label_rgb(lm[cy0:cy1, cx0:cx1])
        reg["crop_box"] = (cx0, cy0, cx1, cy1)
        reg["crop"] = crop
        reg["label_crop"] = lab
        reg["lm_crop"] = lm[cy0:cy1, cx0:cx1]
        rows.append(reg)

    RH, HDR = 430, 62
    W = 2000
    H = 100 + len(rows) * (HDR + RH + 45) + 40
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((30, 14), f"g{gi} · 可疑区域裁剪：原图 | 最终 2D 标签", font=fnt(28, True), fill=(15, 15, 15))
    d.text((30, 52), "红框=最终标签区域框（不是 GDINO 框） · 标签图为 label_map 调色板，深色=unknown · area_cap 状态=不可追溯",
           font=fnt(16), fill=(110, 60, 20))

    y = 100
    for reg in rows:
        cid = reg["cls"]
        ids = reg["ids"]
        # header
        line1 = f"class {cid:02d} {NAMES[cid]} · instance {', '.join(str(v) for v in ids)} · {reg['note']}"
        d.text((30, y), line1, font=fnt(20, True), fill=(20, 20, 20))
        line2 = f"最终标签区域 bbox=({reg['bbox'][0]},{reg['bbox'][1]},{reg['bbox'][2]},{reg['bbox'][3]}) · 实例数={len(ids)} · 连通域=1/实例（本轮已核对）"
        d.text((30, y + 27), line2, font=fnt(16), fill=(70, 70, 70))

        p1 = (30, y + HDR, 950, RH)
        p2 = (1020, y + HDR, 950, RH)
        o1 = fit_paste(sheet, Image.fromarray(reg["crop"]), p1)
        o2 = fit_paste(sheet, Image.fromarray(reg["label_crop"]), p2)
        box_txt = "最终标签区域框" if len(ids) == 1 else "最终标签区域框（多实例 union）"
        draw_box(d, o1, reg["bbox"], reg["crop_box"], box_txt, fnt(17, True), 2000)
        draw_box(d, o2, reg["bbox"], reg["crop_box"], box_txt, fnt(17, True), 2000)
        d.text((30, y + HDR + RH + 4), "原图裁剪", font=fnt(16), fill=(40, 40, 40))
        d.text((1020, y + HDR + RH + 4), "最终 2D 标签裁剪", font=fnt(16), fill=(40, 40, 40))
        # per-row legend: classes present in this crop
        present = Counter(int(v) for v in reg["lm_crop"].ravel() if v > 0).most_common(6)
        lx = 30
        for cid, _ in present:
            d.rectangle([lx, y + HDR + RH + 24, lx + 12, y + HDR + RH + 36],
                        fill=tuple(int(v) for v in PALETTE[cid]), outline=(120, 120, 120))
            txt = f"{cid:02d} {NAMES[cid]}"
            d.text((lx + 17, y + HDR + RH + 22), txt, font=fnt(12), fill=(50, 50, 50))
            lx += 17 + int(d.textlength(txt, font=fnt(12))) + 18
        y += HDR + RH + 45

    fn = f"{outdir}/crops/g{gi}_crops.jpg"
    sheet.save(fn, "JPEG", quality=91, optimize=True)
    for reg in rows:
        Image.fromarray(reg["crop"]).save(f"{outdir}/crops/g{gi}_{reg['tag']}_orig.jpg", "JPEG", quality=92, optimize=True)
        Image.fromarray(reg["label_crop"]).save(f"{outdir}/crops/g{gi}_{reg['tag']}_label.jpg", "JPEG", quality=92, optimize=True)
    return fn


def main():
    tables_only = "--tables-only" in sys.argv
    only = set(a for a in sys.argv[1:] if not a.startswith("--")) or set(ALL_FRAMES)
    frames = [gi for gi in ALL_FRAMES if gi in only]
    for sub in ("full", "crops", "csv"):
        os.makedirs(f"{OUT}/{sub}", exist_ok=True)

    all_rows, suspect_rows, rejected_rows = [], [], []
    checks = {}
    manifest = dict(generated=time.strftime("%Y-%m-%d %H:%M:%S"), frames=frames,
                    palette_source="pipeline/gate3_vote.py PALETTE",
                    vocab=VOCAB, vocab_sha256=sha256(VOCAB),
                    notes=["read-only render from saved NPZ + original JPG",
                           "no GDINO/SAM2/3D vote rerun", "no parameter change",
                           "boxes are final label region boxes, not GDINO boxes",
                           "area_cap status for final instances is not traceable"],
                    inputs={}, outputs=[])

    for gi in frames:
        npz = f"{SEG}/seg_{gi}.npz"
        meta = f"{SEG}/seg_{gi}_meta.json"
        z = np.load(npz)
        lm = z["label_map"]
        cf = z["conf_map"].astype(np.float32)
        im = z["parent_instance_map"]
        if not np.array_equal(lm, z["parent_class_map"]):
            raise RuntimeError(f"g{gi}: label_map != parent_class_map")
        row = FRAME_META[gi]
        m = MANIFEST_MAP[gi]
        jpg = os.path.join(PHOTO_ROOT, m["flight"], m["filename"])
        img = load_rgb2048(jpg)
        if img.shape != (1365, 2048, 3):
            raise RuntimeError(f"g{gi}: unexpected image shape {img.shape}")

        comps = comp_rows(lm, im, cf)
        insts = inst_rows_from_comps(comps)
        chk = verify_from_comps(comps)
        checks[gi] = chk
        inst_by_id = {r["instance_id"]: r for r in insts}
        for r in comps:
            iid = r["instance_ids"][0] if len(r["instance_ids"]) == 1 else None
            ir = inst_by_id.get(iid) if iid is not None else None
            all_rows.append(dict(
                frame_id=gi, filename=row["filename"], class_id=r["class_id"],
                class_name=r["class_name"], instance_id=(iid if iid is not None else "MULTI"),
                component_index=r["component_index"],
                n_components_for_instance=(ir["n_components"] if ir else "不可追溯"),
                n_instances_in_component=r["n_instances_in_component"],
                bbox_x0=r["bbox"][0], bbox_y0=r["bbox"][1], bbox_x1=r["bbox"][2], bbox_y1=r["bbox"][3],
                pixels=r["pixels"], frame_fraction=round(r["pixels"] / lm.size, 6),
                mean_conf=round(r["mean_conf"], 4), min_conf=round(r["min_conf"], 4), max_conf=round(r["max_conf"], 4),
                vocab_area_cap=CLASS_SPEC[r["class_id"]]["area_cap"],
                vocab_area_range_m2="/".join(str(v) for v in CLASS_SPEC[r["class_id"]].get("area_range_m2", [])),
                area_cap_status="不可追溯", source_status="不可追溯",
                note="post-arbitration connected component; bbox is final-label region box, not GDINO box",
            ))
            if r["class_id"] in (13, 15, 19) or (r["class_id"] in (1, 6, 7, 9, 11) and r["pixels"] >= 1000):
                suspect_rows.append(all_rows[-1])

        for rej in json.load(open(meta, encoding="utf-8")).get("rejected", []):
            rejected_rows.append(dict(
                frame_id=gi, filename=row["filename"], class_id=rej.get("class_id"),
                class_name=NAMES.get(int(rej.get("class_id", 0)), ""),
                score=rej.get("score"), frac=rej.get("frac"), cap=rej.get("cap"),
                reason=rej.get("reason"), source=rej.get("source"),
                note=f"from seg_{gi}_meta.json rejected list; no box coordinates; not drawable",
            ))

        if not tables_only:
            render_full(gi, img, lm, row, OUT)
            render_crops(gi, img, lm, REGIONS[gi], OUT)
        manifest["inputs"][gi] = dict(
            npz=npz, npz_sha256=sha256(npz), meta=meta, meta_sha256=sha256(meta),
            jpg=jpg, jpg_size=os.path.getsize(jpg),
        )
        print(f"g{gi} done: instances={chk['n_instances']} components={chk['n_components']} "
              f"splits={chk['n_instance_splits']} merges={chk['n_component_merges']}", flush=True)

    def write_csv(path, rows):
        if not rows:
            return
        keys = list(rows[0].keys())
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    write_csv(f"{OUT}/csv/components_all.csv", all_rows)
    write_csv(f"{OUT}/csv/components_suspect.csv", suspect_rows)
    write_csv(f"{OUT}/csv/meta_rejected.csv", rejected_rows)
    json.dump(checks, open(f"{OUT}/csv/instance_component_check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    for root, _, files in os.walk(OUT):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            manifest["outputs"].append(dict(path=p, sha256=sha256(p), size=os.path.getsize(p)))
    json.dump(manifest, open(f"{OUT}/audit_manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("AUDIT_DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
