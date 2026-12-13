#!/usr/bin/env python3
"""T05: freeze photo identity and semantic splits against a COLMAP model.

The manifest is authoritative for ``global_index`` and ``split``.  A model
image is matched by exact basename inside one region; ambiguous basenames are
rejected rather than resolved by a file-number guess.
"""
import csv
import json
import os

REQUIRED = ("global_index", "flight", "filename", "split", "in_region_A", "in_region_B")
VALID_SPLITS = {"train", "val", "test"}


def load_manifest(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("manifest is empty")
    missing = [k for k in REQUIRED if k not in rows[0]]
    if missing:
        raise ValueError(f"manifest missing columns: {missing}")

    seen_index = set()
    seen_rel = {}
    for n, row in enumerate(rows, start=2):
        for key in REQUIRED:
            if not str(row.get(key, "")).strip():
                raise ValueError(f"manifest line {n}: empty {key}")
        try:
            gi = int(row["global_index"])
        except ValueError as e:
            raise ValueError(f"manifest line {n}: bad global_index") from e
        if gi in seen_index:
            raise ValueError(f"duplicate global_index: {gi}")
        seen_index.add(gi)
        if row["split"] not in VALID_SPLITS:
            raise ValueError(f"manifest line {n}: invalid split {row['split']!r}")
        rel = os.path.join(row["flight"], row["filename"])
        if rel in seen_rel:
            raise ValueError(f"duplicate relative path: {rel}")
        seen_rel[rel] = n
    return rows


def _region(rows, region):
    if region not in ("A", "B"):
        raise ValueError("region must be A or B")
    key = f"in_region_{region}"
    return [r for r in rows if str(r.get(key, "0")).strip() == "1"]


def _basename_map(rows):
    out = {}
    for row in rows:
        base = os.path.basename(row["filename"])
        if base in out:
            raise ValueError(
                f"ambiguous basename {base!r}: {out[base]['flight']}/{out[base]['filename']} "
                f"and {row['flight']}/{row['filename']}")
        out[base] = row
    return out


def freeze_region(manifest_path, model, region="A"):
    """Return (frames, audit) for one region and a ColmapModel-like object.

    ``model`` may be a ColmapModel or any object exposing ``images`` (a dict of
    image_id -> record with ``name`` and ``camera_id``).
    """
    rows = load_manifest(manifest_path)
    region_rows = _region(rows, region)
    by_base = _basename_map(region_rows)

    model_by_base = {}
    for image_id, image in model.images.items():
        base = os.path.basename(image["name"])
        if base in model_by_base:
            raise ValueError(f"model has ambiguous image basename: {base}")
        model_by_base[base] = (image_id, image)

    frames = []
    missing = []
    for base, (image_id, image) in model_by_base.items():
        row = by_base.get(base)
        if row is None:
            missing.append(base)
            continue
        frames.append({
            "global_index": int(row["global_index"]),
            "flight": row["flight"],
            "relative_path": os.path.join(row["flight"], row["filename"]),
            "filename": row["filename"],
            "image_id": int(image_id),
            "camera_id": int(image["camera_id"]),
            "split": row["split"],
            "region": region,
        })
    extra = sorted(set(by_base) - set(model_by_base))
    extra_model = sorted(set(model_by_base) - set(by_base))
    frames.sort(key=lambda r: r["global_index"])
    split_counts = {s: sum(1 for r in frames if r["split"] == s) for s in ("train", "val", "test")}
    audit = {
        "region": region,
        "model_images": len(model_by_base),
        "manifest_region_rows": len(region_rows),
        "matched": len(frames),
        "missing_model_images": len(missing),
        "missing_sample": missing[:20],
        "extra_manifest_images": len(extra),
        "extra_sample": extra[:20],
        "extra_model_images": len(extra_model),
        "extra_model_sample": extra_model[:20],
        "splits": split_counts,
        "ambiguous_basenames": 0,
    }
    return frames, audit


def write_outputs(out_dir, frames, audit):
    os.makedirs(out_dir, exist_ok=True)
    frames_path = os.path.join(out_dir, "frames.csv")
    fields = ["global_index", "flight", "relative_path", "filename", "image_id",
              "camera_id", "split", "region"]
    with open(frames_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(frames)
    audit_path = os.path.join(out_dir, "split_audit.csv")
    with open(audit_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit.keys()))
        w.writeheader()
        w.writerow(audit)
    summary_path = os.path.join(out_dir, "manifest_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"frames_path": frames_path, "audit_path": audit_path,
                   "audit": audit}, f, ensure_ascii=False, indent=2)
    return frames_path, audit_path, summary_path
