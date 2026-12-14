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


def _row_rel(row):
    return os.path.join(row["flight"], row["filename"])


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

    Matching order: exact model relative path -> unique basename inside the
    region.  A basename fallback is recorded so the ambiguity can be audited,
    and it is refused when the model actually carries a path prefix.
    """
    rows = load_manifest(manifest_path)
    region_rows = _region(rows, region)
    by_base = _basename_map(region_rows)
    by_rel = {_row_rel(r).replace(os.sep, "/"): r for r in region_rows}

    model_by_base = {}
    for image_id, image in model.images.items():
        base = os.path.basename(image["name"])
        model_by_base.setdefault(base, []).append((image_id, image))

    frames = []
    missing = []
    ambiguous = []
    for image_id, image in model.images.items():
        name = str(image["name"]).replace(os.sep, "/")
        row = None
        basis = None
        if "/" in name and name in by_rel:
            row = by_rel[name]
            basis = "relative_path"
        if row is None:
            cands = model_by_base.get(os.path.basename(name), [])
            if "/" in name:
                missing.append(name)
                continue
            if len(cands) > 1:
                ambiguous.append(os.path.basename(name))
                continue
            row = by_base.get(os.path.basename(name))
            if row is not None:
                basis = "basename_unique"
        if row is None:
            missing.append(name)
            continue
        frames.append({
            "global_index": int(row["global_index"]),
            "flight": row["flight"],
            "relative_path": _row_rel(row).replace(os.sep, "/"),
            "filename": row["filename"],
            "image_id": int(image_id),
            "camera_id": int(image["camera_id"]),
            "split": row["split"],
            "region": region,
            "match_basis": basis,
        })
    extra = sorted(set(by_rel) - {r["relative_path"] for r in frames})
    extra_model = sorted(missing)
    frames.sort(key=lambda r: r["global_index"])
    split_counts = {s: sum(1 for r in frames if r["split"] == s) for s in ("train", "val", "test")}
    audit = {
        "region": region,
        "model_images": len(model.images),
        "manifest_region_rows": len(region_rows),
        "matched": len(frames),
        "missing_model_images": len(missing),
        "missing_sample": missing[:20],
        "ambiguous_basenames": len(ambiguous),
        "ambiguous_sample": sorted(set(ambiguous))[:20],
        "extra_manifest_images": len(extra),
        "extra_sample": extra[:20],
        "extra_model_images": len(extra_model),
        "extra_model_sample": extra_model[:20],
        "splits": split_counts,
        "match_basis": {
            "relative_path": sum(1 for r in frames if r["match_basis"] == "relative_path"),
            "basename_unique": sum(1 for r in frames if r["match_basis"] == "basename_unique"),
        },
    }
    return frames, audit



def write_outputs(out_dir, frames, audit):
    os.makedirs(out_dir, exist_ok=True)
    frames_path = os.path.join(out_dir, "frames.csv")
    fields = ["global_index", "flight", "relative_path", "filename", "image_id",
              "camera_id", "split", "region", "match_basis"]
    with open(frames_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(frames)
    selected_path = os.path.join(out_dir, "selected_train.csv")
    sel_fields = ["global_index", "flight", "relative_path", "filename", "image_id",
                  "camera_id", "split"]
    with open(selected_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sel_fields)
        w.writeheader()
        w.writerows([{k: r[k] for k in sel_fields} for r in frames if r["split"] == "train"])
    audit_path = os.path.join(out_dir, "split_audit.csv")
    with open(audit_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit.keys()))
        w.writeheader()
        w.writerow(audit)
    summary_path = os.path.join(out_dir, "manifest_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"frames_path": frames_path, "selected_train_path": selected_path,
                   "audit_path": audit_path, "audit": audit}, f,
                  ensure_ascii=False, indent=2)
    return frames_path, selected_path, audit_path, summary_path
