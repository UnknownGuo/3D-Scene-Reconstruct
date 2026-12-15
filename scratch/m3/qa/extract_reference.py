"""Read-only Blender export of historical human segmentations for audit only.

Run with Blender --background --factory-startup --disable-autoexec and
--python-exit-code 1. No source blend is saved or modified.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 21), b""):
            h.update(b)
    return h.hexdigest()


def main():
    import bpy

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--kind", choices=["buildings", "broad"], required=True)
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    path = Path(bpy.data.filepath)
    if not path.is_file():
        raise ValueError("no historic source")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    source_hash = digest(path)
    records = []
    for i, obj in enumerate(sorted(bpy.data.objects, key=lambda o: o.name)):
        if obj.type != "MESH":
            continue
        mesh = obj.data
        mats = [m.name if m else "" for m in mesh.materials]
        row = dict(
            name=obj.name,
            vertices=len(mesh.vertices),
            polygons=len(mesh.polygons),
            materials=mats,
            collections=[c.name for c in obj.users_collection],
            semantic=str(obj.get("semantic_category", "")),
            status=str(obj.get("segmentation_status", "")),
        )
        records.append(row)
        if not len(mesh.polygons):
            row["excluded"] = "empty historical object"
            continue
        if args.kind == "buildings" and not obj.name.startswith("jianzhu_"):
            row["excluded"] = "no independent building id"
            continue
        matrix = np.array(obj.matrix_world, dtype=float)
        v = np.empty(3 * len(mesh.vertices), np.float32)
        mesh.vertices.foreach_get("co", v)
        v = v.reshape(-1, 3)
        for start in range(0, len(v), 200000):
            sl = slice(start, start + 200000)
            v[sl] = v[sl] @ matrix[:3, :3].T + matrix[:3, 3]
        if not np.isfinite(v).all():
            raise ValueError("nonfinite reference")
        mesh.calc_loop_triangles()
        f = np.empty(3 * len(mesh.loop_triangles), np.int32)
        mesh.loop_triangles.foreach_get("vertices", f)
        f = f.reshape(-1, 3)
        which = np.empty(len(f), np.int32)
        mesh.loop_triangles.foreach_get("material_index", which)
        if which.min() < 0 or which.max() >= len(mats):
            raise ValueError(f"reference missing material on {obj.name}")
        output = out / f"obj_{i:04d}.npz"
        np.savez(output, v=v, f=f, material=which)
        row.update(
            file=output.name,
            sha256=digest(output),
            triangles=len(f),
            lo=v.min(0).tolist(),
            hi=v.max(0).tolist(),
        )
        del v, f, which
    if digest(path) != source_hash:
        raise RuntimeError("source changed during survey")
    result = dict(
        purpose="audit only, never model input",
        kind=args.kind,
        blender=bpy.app.version_string,
        source=path.name,
        sha256=source_hash,
        objects=records,
    )
    (out / "reference.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(path.name, len(records), sum("file" in r for r in records), flush=True)


if __name__ == "__main__":
    main()
