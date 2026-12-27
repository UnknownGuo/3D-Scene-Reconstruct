"""Verify the actual unmerged Sionna graph against its manifest.

Run with the dedicated RT interpreter. The scene directory supplies artifacts,
never Python implementations of the checks.
"""

import hashlib
import importlib.metadata as im
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

if __package__:
    from . import rtmodel as mesh
    from . import scene_tools as api
else:
    # The isolated interpreter (-I) omits the script directory from sys.path.
    # Resolve only the trusted siblings of this script, independent of the working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import rtmodel as mesh
    import scene_tools as api


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(v, m):
    if not v:
        raise RuntimeError(m)


def _runtime():
    """Select the original solver backend only when a verification is requested."""
    import mitsuba as mi

    if mi.variant() is None:
        mi.set_variant("llvm_ad_mono_polarized")
    import drjit as dr

    dr.set_thread_count(int(os.environ.get("DRJIT_NUM_THREADS", "4")))
    from sionna.rt import load_scene

    return mi, load_scene


def _check_shape(shape, item):
    """Check the solver's buffers, not just the source mesh on disk."""
    obj = item["id"]
    native = shape.mi_mesh
    require(
        native.id() == item["shape_id"]
        and shape.name == obj
        and shape.radio_material.name == item["radio_material"],
        ("object binding", obj),
    )
    require(
        native.vertex_count() == item["vertices"] and native.face_count() == item["faces"],
        ("counts", obj),
    )
    require(not native.has_vertex_normals(), ("normals", obj))
    vertices = native.vertex_positions_buffer().numpy().reshape(-1, 3).astype("<f4", copy=False)
    faces = native.faces_buffer().numpy().reshape(-1, 3).astype("<i4", copy=False)
    require(
        mesh.digest(vertices) == item["xyz_sha256"] and mesh.digest(faces) == item["tri_sha256"],
        ("solver changed indices or vertex positions", obj),
    )
    require(np.array_equal([vertices.min(0), vertices.max(0)], item["bbox_m"]), "bbox")
    return len(vertices), len(faces)


def _check_material(shape, item, materials):
    expected = mesh.frequency_params(
        materials, item["material"], materials["reference_frequency_hz"]
    )
    actual = {name: float(getattr(shape.radio_material, name)[0]) for name in expected}
    require(
        all(np.isclose(actual[k], v, rtol=2.0e-6, atol=1.0e-9) for k, v in expected.items()),
        ("material", item["radio_material"], actual, expected),
    )
    return actual


def _check_objects(scene, manifest, materials):
    items = manifest["objects"]
    require(set(scene.objects) == {item["id"] for item in items}, "shapes differ")
    require(
        set(scene.radio_materials) == {item["radio_material"] for item in items}, "materials differ"
    )
    tags, ids = {}, {}
    faces = vertices = solids = 0
    for i, item in enumerate(items):
        shape = scene.objects[item["id"]]
        nv, nf = _check_shape(shape, item)
        key = item["radio_material"]
        if key not in tags:
            tags[key] = _check_material(shape, item, materials)
        ids[item["id"]] = int(shape.object_id)
        faces += nf
        vertices += nv
        solids += item["kind"] != "terrain"
        if i and not i % 500:
            print("checked", i, faces, flush=True)
    require(len(set(ids.values())) == len(items) and manifest["faces"] == faces, "total geometry")
    return {
        "mesh_id_count": len(ids),
        "faces": faces,
        "solids": solids,
        "vertices": vertices,
        "properties": tags,
        "shape_map_sha256": hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest(),
    }


def run(folder, report, require_complete=True):
    mi, load_scene = _runtime()
    folder = Path(folder).resolve()
    start = time.monotonic()
    md = api.info(folder)
    used = md["objects"]
    materials = json.loads((folder / "materials.json").read_bytes())
    version = im.version("sionna-rt")
    require(version.startswith("2.2."), "wrong runtime")
    if require_complete:
        require(md["export_scope"] == "scene", "engineering sample")
    require(md["merge_shapes"] is False and len(used) == md["object_count"], "shape count")
    mesh.validate_xml(folder, used, md["scene"])
    scene = load_scene(str(folder / md["scene"]), merge_shapes=False)
    elapsed = time.monotonic() - start
    print("Loaded", md["site"], len(scene.objects), len(scene.radio_materials), version, elapsed)
    geometry = _check_objects(scene, md, materials)
    require(md["face_hash"] == sha(folder / "faces.bin"), "semantic label hash")
    transform = folder / "geo_transform.json"
    origin = api.from_local(0, 0, 0, source=transform)
    back = api.to_local(*origin, source=transform)
    require(np.linalg.norm(back) < 0.001, "geographic roundtrip")
    files = (
        "geo.py",
        "geo_transform.json",
        "materials.json",
        "manifest.json",
        md["scene"],
        "scene_tools.py",
        "rtmodel.py",
    )
    summary = {
        "status": "pass",
        "scope": md["export_scope"],
        "site": md["site"],
        "stage": md["stage"],
        "version": version,
        "mitsuba": mi.__version__,
        "variant": mi.variant(),
        "merge_shapes": False,
        "mesh_id_count": geometry["mesh_id_count"],
        "faces": geometry["faces"],
        "solids": geometry["solids"],
        "vertices": geometry["vertices"],
        "properties": geometry["properties"],
        "load_seconds": elapsed,
        "file_sha256": {f: sha(folder / f) for f in files},
        "all_positions_bitwise": True,
        "all_indices_bitwise": True,
        "shape_map_sha256": geometry["shape_map_sha256"],
        "seconds": time.monotonic() - start,
    }
    report = Path(report)
    report.parent.mkdir(exist_ok=True, parents=True)
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    print(
        "OK",
        md["site"],
        md["stage"],
        geometry["faces"],
        geometry["mesh_id_count"],
        len(geometry["properties"]),
    )


if __name__ == "__main__":
    run(*sys.argv[1:3], require_complete="--probe" not in sys.argv)
