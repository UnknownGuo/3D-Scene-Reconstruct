#!/usr/bin/env python3
"""T14: per-image depth/normal inventory for a COLMAP dense workspace.

Read-only.  Verifies header, channels, resolution, finite values, valid-depth
fraction, normal length at valid depth, pair completeness and image size.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys

try:
    import cv2
except ImportError:  # Windows 5090 portable Python has PIL but no cv2
    cv2 = None
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_array(path):
    with open(path, "rb") as f:
        raw = f.read()
    parts = []
    i = 0
    while len(parts) < 3:
        j = raw.index(b"&", i)
        parts.append(int(raw[i:j]))
        i = j + 1
    w, h, c = parts
    arr = np.frombuffer(raw[i:], "<f4")
    if arr.size != w * h * c:
        raise ValueError(f"{path}: header {w}x{h}x{c} but {arr.size} floats")
    return arr.reshape(c, h, w).transpose(1, 2, 0), i


def inventory(ws, out_dir, image_limit=None, references=None):
    depth_dir = os.path.join(ws, "stereo", "depth_maps")
    normal_dir = os.path.join(ws, "stereo", "normal_maps")
    image_dir = os.path.join(ws, "images")
    os.makedirs(out_dir, exist_ok=True)
    suffix = ".geometric.bin"
    def files(root, pattern):
        return {f.relative_to(root).as_posix(): str(f)
                for f in Path(root).rglob(pattern) if f.is_file()}
    depths = sorted(files(depth_dir, "*" + suffix))
    normals = set(files(normal_dir, "*" + suffix))
    images = files(image_dir, "*")
    expected = {n + suffix for n in images if Path(n).suffix.lower() in
                {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}}
    if references:
        refs = [n.strip() for n in Path(references).read_text(encoding="utf-8-sig").splitlines() if n.strip()]
        if not refs or len(set(refs)) != len(refs):
            raise ValueError("empty or duplicate reference list")
        expected = {n + suffix for n in refs}
    rows = []
    anomalies = [{"image": n, "reason": "missing depth or unexpected reference"}
                 for n in sorted(expected.symmetric_difference(depths))]
    all_depths = set(depths)
    if image_limit:
        depths = depths[:image_limit]
    for i, name in enumerate(depths):
        rec = {"image": name, "ok": 1, "notes": ""}
        dp = os.path.join(depth_dir, name)
        npth = os.path.join(normal_dir, name)
        try:
            d, off = read_array(dp)
            rec["depth_bytes"] = os.path.getsize(dp)
            rec["depth_sha256"] = sha256(dp)[:16]
            rec["width"], rec["height"] = int(d.shape[1]), int(d.shape[0])
            rec["depth_channels"] = int(d.shape[2])
            rec["depth_parse_offset"] = off
            if d.shape[2] != 1:
                raise ValueError(f"depth channels {d.shape[2]} != 1")
            finite = np.isfinite(d[..., 0])
            valid = finite & (d[..., 0] > 0)
            rec["depth_valid_fraction"] = round(float(valid.mean()), 6)
            rec["depth_finite_fraction"] = round(float(finite.mean()), 6)
            rec["depth_min_positive"] = round(float(d[..., 0][valid].min()), 4) if valid.any() else None
            rec["depth_median_positive"] = round(float(np.median(d[..., 0][valid])), 4) if valid.any() else None
            if name not in normals:
                raise ValueError("normal map missing")
            n, noff = read_array(npth)
            rec["normal_bytes"] = os.path.getsize(npth)
            rec["normal_sha256"] = sha256(npth)[:16]
            rec["normal_channels"] = int(n.shape[2])
            rec["normal_parse_offset"] = noff
            if n.shape[:2] != d.shape[:2]:
                raise ValueError(f"normal size {n.shape[:2]} != depth {d.shape[:2]}")
            if n.shape[2] != 3:
                raise ValueError(f"normal channels {n.shape[2]} != 3")
            nv = n[valid]
            nfin = np.isfinite(nv).all(axis=1) if len(nv) else np.zeros(0, bool)
            rec["normal_finite_at_valid"] = round(float(nfin.mean()), 6) if len(nv) else None
            if nfin.any():
                ln = np.linalg.norm(nv[nfin], axis=1)
                rec["normal_len_p01"] = round(float(np.percentile(ln, 1)), 6)
                rec["normal_len_p50"] = round(float(np.percentile(ln, 50)), 6)
                rec["normal_len_p99"] = round(float(np.percentile(ln, 99)), 6)
                rec["normal_len_gt_0_9_fraction"] = round(float((ln > 0.9).mean()), 6)
                rec["normal_len_zero_fraction"] = round(float((ln == 0).mean()), 6)
            else:
                rec["normal_len_p01"] = rec["normal_len_p50"] = rec["normal_len_p99"] = None
                rec["normal_len_gt_0_9_fraction"] = rec["normal_len_zero_fraction"] = None
            img = images.get(name[:-len(".geometric.bin")])
            if img is None:
                raise ValueError("missing image")
            else:
                if cv2 is not None:
                    im = cv2.imread(img, cv2.IMREAD_UNCHANGED)
                    shape = (im.shape[1], im.shape[0]) if im is not None else None
                else:
                    from PIL import Image
                    with Image.open(img) as im:
                        shape = im.size
                        im.load()  # Validate pixel data, not just the image header.
                rec["image_size"] = f"{shape[0]}x{shape[1]}" if shape else "unreadable"
                if shape is None:
                    raise ValueError("unreadable image")
                if shape != (d.shape[1], d.shape[0]):
                    raise ValueError(f"image {shape[0]}x{shape[1]} != depth")
            if not valid.any():
                raise ValueError("no valid depth")
            if not finite.all() or not nfin.all() or not (np.abs(ln - 1) < 0.001).all():
                raise ValueError("nonfinite depth or invalid normal at valid depth")
        except Exception as e:  # noqa: BLE001
            rec["ok"] = 0
            rec["notes"] = str(e)
            anomalies.append({"image": name, "reason": str(e)})
        rows.append(rec)
        if (i + 1) % 50 == 0:
            print(f"[{i+1}/{len(depths)}]", flush=True)
    extra_normals = sorted(normals - all_depths)
    for name in extra_normals:
        anomalies.append({"image": name, "reason": "normal map without depth map"})
    fields = ["image", "ok", "notes", "depth_bytes", "depth_sha256", "width", "height",
              "depth_channels", "depth_parse_offset", "depth_valid_fraction",
              "depth_finite_fraction", "depth_min_positive", "depth_median_positive",
              "normal_bytes", "normal_sha256", "normal_channels", "normal_parse_offset",
              "normal_finite_at_valid", "normal_len_p01", "normal_len_p50",
              "normal_len_p99", "normal_len_gt_0_9_fraction",
              "normal_len_zero_fraction", "image_size"]
    csv_path = os.path.join(out_dir, "depth_inventory.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    valid_fracs = [r["depth_valid_fraction"] for r in rows if r.get("ok")]
    normal_cov = [r["normal_len_gt_0_9_fraction"] for r in rows
                  if r.get("ok") and r.get("normal_len_gt_0_9_fraction") is not None]
    summary = {
        "workspace": str(ws),
        "input_type": "geometric",
        "normal_length_tolerance": 0.001,
        "depth_files": len(all_depths),
        "reference_sha256": sha256(references) if references else None,
        "expected": len(expected),
        "paired_files": len(all_depths & normals & expected),
        "examined": len(rows),
        "normal_files": len(normals),
        "paired_ok": sum(1 for r in rows if r.get("ok")),
        "failed": sum(1 for r in rows if not r.get("ok")),
        "extra_normals": len(extra_normals),
        "depth_valid_fraction_min": min(valid_fracs) if valid_fracs else None,
        "depth_valid_fraction_median": float(np.median(valid_fracs)) if valid_fracs else None,
        "normal_len_gt_0_9_min": min(normal_cov) if normal_cov else None,
        "normal_len_gt_0_9_median": float(np.median(normal_cov)) if normal_cov else None,
        "anomalies": anomalies[:50],
        "depth_inventory_csv": csv_path,
        "verdict": "PASS" if not anomalies and rows and len(rows) == len(expected) else "FAIL",
    }
    json.dump(summary, open(os.path.join(out_dir, "fusion_manifest.json"), "w"),
              ensure_ascii=False, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--references", help="frozen image names, one per line; defaults to workspace images")
    a = ap.parse_args()
    s = inventory(a.workspace, a.out, a.limit or None, a.references)
    print(json.dumps(s, ensure_ascii=False, indent=2)[:4000])
    if s["verdict"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
