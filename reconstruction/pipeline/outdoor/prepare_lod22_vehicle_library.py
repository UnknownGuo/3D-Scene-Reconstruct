"""Repack a verified closed vehicle library as Outdoor templates, without remeshing.

Both input libraries are supplied locally. The repaired manifest's digest must
come from a prior trusted producer receipt, not from the destination.
"""
import argparse
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from coreio import P, load, require, save, sha
from scene_pipeline.bridge.components import closed
from triangulate import stable_faces

CATALOG = P / "assets/vehicles/library.json"


def template_file(root, filename):
    path = root / filename
    require(path.is_file() and path.resolve() == path, f"missing or linked template: {filename}")
    return path


def validate_solid(v, f):
    from igl.copyleft.cgal import remesh_self_intersections

    require(v.ndim == 2 and v.shape[1] == 3 and np.isfinite(v).all(), "invalid vertices")
    require(f.ndim == 2 and f.shape[1] == 3 and len(f) > 0 and f.dtype.kind in "iu"
            and f.min() >= 0 and f.max() < len(v), "invalid faces")
    require(closed(v, f), "invalid closed vehicle shell")
    t = v[f]
    require((np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 0).all(),
            "degenerate vehicle triangle")
    _, _, hits, _, _ = remesh_self_intersections(v, f.astype("i8", copy=False), detect_only=True)
    require(not len(hits), "self-intersecting vehicle shell")


def validate_views(v, f):
    """Check source precision and Blender's retessellated float32 view."""
    validate_solid(v, f)
    g, _ = stable_faces(v, f)
    validate_solid(v.astype(np.float32).astype(float), g)


def pack(raw, repaired, proof):
    raw_vertices = raw["v"]
    raw_faces = raw["f"]
    colors = raw["rgb"]
    names = raw["names"].astype(str)
    contact = raw["contacts"]
    wheels = np.char.startswith(names, "wheel")
    require(raw_vertices.ndim == 2 and raw_vertices.shape[1] == 3 and np.isfinite(raw_vertices).all()
            and names.shape == (len(raw_vertices),) and colors.shape == raw_vertices.shape
            and colors.dtype == np.uint8 and wheels.any() and (~wheels).any(), "invalid source vehicle")
    require(contact.shape == (4, 3) and np.isfinite(contact).all()
            and np.array_equal(contact, repaired["contacts"]), "vehicle contacts changed")
    require(repaired["n"].shape == () and int(repaired["n"]) == 5 and len(proof["parts"]) == 5,
            "expected body and four wheels")
    vertices, faces, rgb, labels, sections = [], [], [], [], []
    offset = 0
    for i, row in enumerate(proof["parts"]):
        v = np.asarray(repaired[f"v{i}"], dtype=np.float64)
        f = repaired[f"f{i}"]
        require(len(v) == row["vertices"] and len(f) == row["faces"]
                and row["open_edges"] == row["non_manifold_edges"] == row["cgal"] == 0,
                "closed part differs from producer receipt")
        validate_views(v, f)
        original = wheels if i else ~wheels
        nearest = cKDTree(raw_vertices[original]).query(v)[1]
        vertices.append(v)
        faces.append(f.astype(np.int32) + offset)
        rgb.append(colors[original][nearest])
        labels.extend([f"wheel-{i:02d}" if i else "body"] * len(v))
        offset += len(v)
        sections.append({"part": i, "vertices": len(v), "faces": len(f)})
    v, f = np.concatenate(vertices), np.concatenate(faces)
    require(len(f) == proof["combined"]["faces"] and len(v) == proof["combined"]["vertices"],
            "closed combined mesh differs from producer receipt")
    # Rounding can create intersections between independently valid parts.
    validate_views(v, f)
    return dict(v=v, f=f, rgb=np.concatenate(rgb), names=np.asarray(labels), contacts=contact), {
        "source_faces": len(raw_faces), "output_faces": len(f), "parts": sections,
        "bounds_delta_m": float(abs(np.stack([v.min(0), v.max(0)])
                                   - np.stack([raw_vertices.min(0), raw_vertices.max(0)])).max()),
        "contact_max_delta_m": 0.0,
    }


def validate_metadata(key, row, proof, vertices, approved):
    # Nominal size (classification) can differ from occupied span (collision).
    # Only a catalog bound to both input meshes can authorize nominal overrides.
    if approved is not None:
        require(row["sha256"] == approved["source_asset_sha256"]
                and proof["sha"] == approved["closed_asset_sha256"], f"vehicle catalog digest mismatch: {key}")
    extent = np.ptp(vertices, axis=0).tolist() if approved is None else None
    for name in ("dims", "span"):
        values = row.get(name)
        reference = extent if approved is None else approved[name]
        require(isinstance(values, list) and len(values) == 3
                and all(type(x) in (int, float) and 0 < x < float("inf") for x in values)
                and values == reference, f"invalid vehicle {name}: {key}")


def prepare(raw, repaired, expected, dest, *, require_catalog=False):
    """The CLI requires the checked-in catalog. Independent libraries need full, mesh-derived metadata."""
    raw, repaired = (Path(p).resolve(strict=True) for p in (raw, repaired))
    target = Path(dest)
    require(not target.is_symlink(), "destination must be new")
    dest = target.resolve()
    require(not dest.exists() and all(not dest.is_relative_to(p) for p in (raw, repaired)),
            "destination must be new and outside the source libraries")
    source = template_file(raw, "library.json")
    reference = template_file(repaired, "manifest.json")
    require(re.fullmatch(r"[a-f0-9]{64}", expected) is not None and sha(reference) == expected,
            "closed library manifest mismatch")
    spec, old = load(source), load(reference)
    config = spec["choices"]
    require(bool(config) and config.keys() <= old.keys(), "missing expected closed vehicles")
    catalog = load(CATALOG)
    pinned = expected == catalog["closed_manifest_sha256"]
    require(pinned or not require_catalog, "closed manifest differs from vehicle catalog")
    roster = catalog["choices"] if pinned else old
    require(config.keys() == roster.keys(), "vehicle library roster mismatch")
    require(dest.parent.is_dir(), "create the destination parent first")
    with TemporaryDirectory(prefix=".vehicle-library-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        result = {}
        for key, row in sorted(config.items()):
            require(re.fullmatch(r"[a-z][a-z0-9_]*", key) is not None, "invalid vehicle template key")
            a = template_file(raw, key + ".npz")
            b = template_file(repaired, key + ".npz")
            proof = old[key]
            require(sha(a) == row["sha256"] == proof["origin_sha"], f"source vehicle digest mismatch: {key}")
            require(sha(b) == proof["sha"], f"closed vehicle digest mismatch: {key}")
            with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
                arrays, details = pack(x, y, proof)
                validate_metadata(key, row, proof, x["v"], roster[key] if pinned else None)
            output = stage / (key + ".npz")
            np.savez(output, **arrays)
            result[key] = dict(row, source_asset_sha256=row["sha256"], closed_asset_sha256=proof["sha"],
                               sha256=sha(output), vertices=len(arrays["v"]), faces=len(arrays["f"]),
                               conversion=details)
        require(sha(reference) == expected, "closed library manifest changed")
        save(stage / "library.json", dict(spec, choices=result, closed_manifest_sha256=expected,
                                          geometry_source="previously verified closed shells; repacked without remeshing"))
        stage.rename(dest)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--closed", type=Path, required=True)
    ap.add_argument("--closed-manifest-sha", required=True)
    ap.add_argument("--dest", type=Path, required=True)
    args = ap.parse_args()
    result = prepare(args.raw, args.closed, args.closed_manifest_sha, args.dest, require_catalog=True)
    print(f"Verified {len(result)} closed templates; converted library: {args.dest}")
