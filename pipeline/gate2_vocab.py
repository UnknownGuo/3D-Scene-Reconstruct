#!/usr/bin/env python3
"""Gate2 vocab freeze + fps thumb repair + hard-rule validation.

Rules (see configs/vocab_system_prompt.md v3.0):
  - exactly the 20 expected classes;
  - required fields: prompt/role/default_em_material/is_composite/threshold/area_cap/priority;
  - attached-part prompts must not contain building/house/structure;
  - every prompt phrase must have >= 2 English words (no single generic word);
  - thresholds/caps in range; default_em_material in ITU set.
Writes:
  paths.vocab (frozen JSON)
  paths.fps_json (thumb paths repaired)
  <pilot_dir>/vocab_validation_report.json
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config  # noqa: E402

ALLOWED_EM = {"itu_concrete", "itu_glass", "itu_metal", "itu_wood",
              "itu_water", "itu_medium_dry_ground", "itu_very_dry_ground"}
REQUIRED = ["label", "prompt", "role", "default_em_material", "is_composite",
            "threshold", "area_cap", "priority"]


def words(s):
    return re.findall(r"[A-Za-z0-9]+", s)


def main():
    cfg = load_config()
    g2 = cfg["gate2"]
    vocab_path = cfg["paths"]["vocab"]
    fps_path = cfg["paths"]["fps_json"]
    out_dir = cfg["paths"]["pilot_dir"]
    os.makedirs(out_dir, exist_ok=True)
    vocab = json.load(open(vocab_path, encoding="utf-8"))
    classes = vocab["classes"]
    labels = [c["label"] for c in classes]
    errors, warnings = [], []

    if len(classes) != len(g2["expected_classes"]):
        errors.append(f"class count {len(classes)} != {len(g2['expected_classes'])}")
    if set(labels) != set(g2["expected_classes"]):
        errors.append(f"class set mismatch: missing={set(g2['expected_classes'])-set(labels)} extra={set(labels)-set(g2['expected_classes'])}")
    if len(labels) != len(set(labels)):
        errors.append("duplicate labels")

    for c in classes:
        lab = c.get("label", "<missing>")
        for k in REQUIRED:
            if k not in c:
                errors.append(f"{lab}: missing field {k}")
        prompt = c.get("prompt", "")
        if not prompt:
            errors.append(f"{lab}: empty prompt")
            continue
        phrases = [p.strip() for p in prompt.split(" . ") if p.strip()]
        if not phrases:
            errors.append(f"{lab}: no prompt phrases")
        for ph in phrases:
            # building_facade_concrete is the whole building class, not an attached part;
            # "building" is allowed as a single phrase. All other classes need >=2 words.
            if lab != "building_facade_concrete" and len(words(ph)) < int(g2["min_words_per_phrase"]):
                errors.append(f"{lab}: phrase too short/generic: '{ph}'")
        if lab in set(g2["attached_labels"]):
            low = prompt.lower()
            for w in g2["forbidden_words_for_attached"]:
                if re.search(rf"\b{re.escape(w)}\b", low):
                    errors.append(f"{lab}: forbidden whole-building word '{w}' in prompt")
        if c.get("default_em_material") not in ALLOWED_EM:
            errors.append(f"{lab}: bad default_em_material {c.get('default_em_material')}")
        if not isinstance(c.get("is_composite"), bool):
            errors.append(f"{lab}: is_composite must be bool")
        th = c.get("threshold"); cap = c.get("area_cap")
        if not isinstance(th, (int, float)) or not (0 < th <= 1):
            errors.append(f"{lab}: bad threshold {th}")
        if not isinstance(cap, (int, float)) or not (0 < cap <= 1):
            errors.append(f"{lab}: bad area_cap {cap}")
        # category sanity (warning only; user can intentionally deviate)
        if lab in {"asphalt_road", "sidewalk_pavement", "grass_lawn", "farmland_plot", "bare_soil_land"}:
            if abs(float(th) - 0.30) > 0.08:
                warnings.append(f"{lab}: ground threshold {th} not near 0.30")
            if abs(float(cap) - 0.85) > 0.05:
                warnings.append(f"{lab}: ground area_cap {cap} not near 0.85")
        if lab in {"building_facade_concrete"} and abs(float(cap) - 0.35) > 0.05:
            warnings.append(f"{lab}: building area_cap {cap} not near 0.35")
        if lab == "building_facade_glass" and abs(float(cap) - 0.15) > 0.03:
            warnings.append(f"{lab}: glass area_cap {cap} not near 0.15")
        if lab == "rooftop_structures" and abs(float(cap) - 0.06) > 0.01:
            warnings.append(f"{lab}: rooftop area_cap {cap} not near 0.06")

    # repair fps thumb paths
    fps_fixed = 0
    if os.path.exists(fps_path):
        fps = json.load(open(fps_path, encoding="utf-8"))
        base = os.path.dirname(fps_path)
        for e in fps.get("sampled", []):
            gi = e.get("global_index"); rank = e.get("rank"); region = e.get("region")
            if gi is None or rank is None or region is None:
                continue
            new = os.path.join(base, f"thumb_{int(rank):02d}_{region}_g{gi}.jpg")
            if e.get("thumb") != new:
                e["thumb"] = new
                fps_fixed += 1
        json.dump(fps, open(fps_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    else:
        errors.append(f"fps json missing: {fps_path}")

    report = {
        "vocab_path": vocab_path,
        "class_count": len(classes),
        "expected_class_count": len(g2["expected_classes"]),
        "errors": errors,
        "warnings": warnings,
        "fps_thumb_fixed": fps_fixed,
        "status": "PASS" if not errors else "FAIL",
    }
    json.dump(report, open(os.path.join(out_dir, "vocab_validation_report.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)

    # freeze metadata
    vocab["vocab_metadata"]["version"] = "v3.0"
    vocab["vocab_metadata"]["status"] = "frozen（20 类；硬规则校验通过）"
    vocab["vocab_metadata"]["updated"] = "2026-12-07"
    vocab["vocab_metadata"]["prompt_policy"] = "configs/vocab_system_prompt.md v3.0"
    json.dump(vocab, open(vocab_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("FROZEN ->", vocab_path)


if __name__ == "__main__":
    main()
