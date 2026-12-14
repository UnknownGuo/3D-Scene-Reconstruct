#!/usr/bin/env python3
"""Strict mesh manifest for a freshly fused region mesh (same shared SfM model).

Reuses the frozen colmap->terra_local transform verbatim from the reference
L1 manifest (identical shared outA_prior/0 model, zero refit). Runs strict
load_mesh; on failure builds the explicit face-exclusion candidate via
scratch/r5/mesh_repair.py (M1 precedent) and binds the candidate digest.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(REPO / "scratch" / "r5"))

import mesh_io  # noqa: E402


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--tag", default="A")
    ap.add_argument("--region", required=True)
    ap.add_argument("--fusion", required=True)
    ap.add_argument("--poisson", required=True)
    ap.add_argument("--milestone", default="M3")
    args = ap.parse_args()

    ref = json.load(open(args.reference, encoding="utf-8"))["meshes"][args.tag]
    path = args.mesh
    repair = None
    try:
        mesh = mesh_io.load_mesh(path)
        raw = "PASS"
    except Exception as exc:  # noqa: BLE001
        raw = "FAIL: %s" % exc
        import mesh_repair
        V, F, _, _ = mesh_repair.read(path)
        badv, exclude, deg, source_faces, used, Fn = mesh_repair.build_candidate(V, F)
        out = path.replace(".ply", "_face_exclusion_candidate.ply")
        mesh_repair.write_ply(out, V[used], Fn)
        mesh = mesh_io.load_mesh(out)
        repair = dict(
            candidate=out, bad_vertices=int(len(badv)), excluded_faces=int(len(exclude)),
            degenerate_faces=int(len(deg)), faces_before=int(len(F)), faces_after=int(len(Fn)),
            vertices_before=int(len(V)), vertices_after=int(len(used)),
        )
        path = out

    entry = dict(
        path=str(Path(path).resolve()),
        digest=mesh_io.mesh_digest(mesh),
        file_sha256=sha256_file(path),
        coordinate_frame=ref["coordinate_frame"],
        units="m", up_axis="z",
        transform=ref["transform"],
        target_frame=ref.get("target_frame"),
        transform_fit=ref.get("transform_fit"),
        vertices=int(len(mesh["vertices"])), faces=int(len(mesh["faces"])),
        degenerate_faces=0,
        provenance=dict(milestone=args.milestone, region=args.region,
                        fusion=args.fusion, poisson=args.poisson,
                        raw_load_mesh=raw, repair=repair),
    )
    manifest = {"meshes": {args.tag: entry}}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(json.dumps({"tag": args.tag, "path": entry["path"], "digest": entry["digest"],
                      "vertices": entry["vertices"], "faces": entry["faces"],
                      "raw_load_mesh": raw, "repair": repair is not None}, ensure_ascii=False))


if __name__ == "__main__":
    main()
