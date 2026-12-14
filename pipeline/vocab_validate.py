#!/usr/bin/env python3
"""T07: strict macro-7 vocabulary validation.

Validation is deliberately separate from FPS sampling and thumbnail repair.
"""
import argparse
import hashlib
import json
import os
import re
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ClassTable  # noqa: E402

ALLOWED_EM = {"itu_concrete", "itu_glass", "itu_metal", "itu_wood",
              "itu_water", "itu_medium_dry_ground", "itu_very_dry_ground"}
REQUIRED = ("label", "class_id", "prompt", "role", "default_em_material",
            "is_composite", "threshold", "area_cap", "priority")
VALID_ROLES = {"surface", "repeatable", "unique_structure"}


def words(s):
    return re.findall(r"[A-Za-z0-9]+", s)


def validate_vocab(vocab, expected_labels, expected_ids=None, min_words=2):
    errors = []
    if not isinstance(vocab, dict):
        return ["vocab must be a JSON object"]
    meta = vocab.get("vocab_metadata")
    if not isinstance(meta, dict):
        errors.append("missing vocab_metadata")
    else:
        if not str(meta.get("version", "")).strip():
            errors.append("vocab_metadata.version is empty")
        if str(meta.get("status", "")).strip() not in ("frozen", "draft"):
            errors.append("vocab_metadata.status must be frozen or draft")
    classes = vocab.get("classes")
    if not isinstance(classes, list) or not classes:
        return errors + ["classes must be a non-empty list"]

    labels = []
    ids = []
    for i, c in enumerate(classes):
        if not isinstance(c, dict):
            errors.append(f"class[{i}] is not an object")
            continue
        for k in REQUIRED:
            if k not in c:
                errors.append(f"class[{i}]: missing {k}")
        label = str(c.get("label", "")).strip()
        if not label:
            errors.append(f"class[{i}]: empty label")
        elif label in labels:
            errors.append(f"duplicate label: {label}")
        labels.append(label)
        try:
            cid = int(c.get("class_id"))
        except (TypeError, ValueError):
            errors.append(f"{label or i}: class_id is not an integer")
            cid = None
        if cid is not None:
            if cid in ids:
                errors.append(f"duplicate class_id: {cid}")
            ids.append(cid)
            if cid == 0:
                errors.append(f"{label}: class_id 0 is reserved for unknown")
        prompt = str(c.get("prompt", "")).strip()
        if not prompt:
            errors.append(f"{label}: empty prompt")
        elif prompt != c.get("prompt") or "\n" in prompt or "  " in prompt:
            errors.append(f"{label}: prompt has surrounding/extra whitespace")
        else:
            for ph in [p.strip() for p in prompt.split(" . ") if p.strip()]:
                if len(words(ph)) < min_words:
                    errors.append(f"{label}: phrase too short/generic: {ph!r}")
        role = c.get("role")
        if role not in VALID_ROLES:
            errors.append(f"{label}: invalid role {role!r}")
        if c.get("default_em_material") not in ALLOWED_EM:
            errors.append(f"{label}: bad default_em_material {c.get('default_em_material')!r}")
        if not isinstance(c.get("is_composite"), bool):
            errors.append(f"{label}: is_composite must be bool")
        for key in ("threshold", "area_cap"):
            v = c.get(key)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (0 < v <= 1):
                errors.append(f"{label}: {key} out of (0,1]: {v!r}")
        if isinstance(c.get("priority"), bool) or not isinstance(c.get("priority"), int):
            errors.append(f"{label}: priority must be int")

    if labels != list(expected_labels):
        errors.append(f"label order mismatch: got={labels} expected={list(expected_labels)}")
    if expected_ids is not None:
        want = list(expected_ids)
        if ids != want:
            errors.append(f"class_id order mismatch: got={ids} expected={want}")
    return errors


def validate_file(path, expected_labels, expected_ids=None, min_words=2):
    vocab = json.load(open(path, encoding="utf-8"))
    return vocab, validate_vocab(vocab, expected_labels, expected_ids, min_words)


def expected_from_config(path, profile="macro7"):
    """Read the frozen expected order from the independent project config."""
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    node = cfg["gate2"][profile]
    labels = list(node["expected_classes"])
    ids = list(node["class_ids"])
    if len(labels) != len(ids):
        raise ValueError(f"config {profile}: expected_classes/class_ids length mismatch")
    return labels, [int(v) for v in ids]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", default=os.path.join(repo, "configs", "scene_vocab_macro7.json"))
    ap.add_argument("--expected", default=None,
                    help="independent expected source: a config YAML (default) or a vocab file")
    ap.add_argument("--profile", default="macro7")
    ap.add_argument("--require-rgb", action="store_true")
    ap.add_argument("--report", default="vocab_validation_report.json")
    ap.add_argument("--min-words", type=int, default=2)
    args = ap.parse_args()
    if args.expected is None:
        args.expected = os.path.join(repo, "configs", "default.yaml")
    if args.expected.endswith((".yaml", ".yml")):
        labels, ids = expected_from_config(args.expected, args.profile)
        expected_source = args.expected
    else:
        # Refuse to validate a file against itself: a reorder would move both sides.
        if os.path.realpath(args.expected) == os.path.realpath(args.vocab):
            raise SystemExit("expected source is the candidate vocab itself; "
                             "use configs/default.yaml or another independent file")
        with open(args.expected, encoding="utf-8") as f:
            ref = json.load(f)
        if isinstance(ref, dict):
            labels = [c["label"] for c in ref["classes"]]
            ids = [int(c["class_id"]) for c in ref["classes"]]
        else:
            labels = [str(x) for x in ref]
            ids = list(range(1, len(labels) + 1))
        expected_source = args.expected
    vocab, errors = validate_file(args.vocab, labels, ids, args.min_words)
    if args.require_rgb:
        t = ClassTable(vocab)
        errors += t.validate(require_rgb=True)
        errors += [e for e in t.validate(require_contiguous=True) if "contiguous" in e]
    report = {"vocab": os.path.abspath(args.vocab),
              "vocab_sha256": _sha256(args.vocab),
              "expected_source": os.path.abspath(expected_source),
              "expected_labels": labels, "expected_ids": ids,
              "errors": errors, "ok": not errors}
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(0 if not errors else 1)



if __name__ == "__main__":
    main()
