#!/usr/bin/env python3
"""Freeze one region's manifest against a COLMAP model (T05)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colmap_io import ColmapModel  # noqa: E402
from manifest_io import freeze_region, write_outputs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--region", default="A", choices=["A", "B"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-missing", action="store_true",
                    help="explicitly allow unmatched model images (audited, not silent)")
    args = ap.parse_args()
    model = ColmapModel.load(args.model)
    frames, audit = freeze_region(args.manifest, model, args.region)
    paths = write_outputs(args.out, frames, audit)
    print(f"frames={len(frames)} splits={audit['splits']} missing={audit['missing_model_images']} "
          f"ambiguous={audit['ambiguous_basenames']} extra_manifest={audit['extra_manifest_images']}")
    for p in paths:
        print(p)
    if (audit["missing_model_images"] or audit["ambiguous_basenames"]) and not args.allow_missing:
        print("FAILED: incomplete manifest freeze; pass --allow-missing to accept the audit",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
