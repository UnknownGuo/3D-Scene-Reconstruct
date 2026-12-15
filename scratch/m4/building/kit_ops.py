"""Create and reopen a local .blend checkpoint with only approved index welds.

Run in factory-startup Blender with script execution disabled. No third-party
addons, decimation, remove-by-distance, face generation or coordinate fitting.
The local patch includes full adjacent triangles, which are context, not an
extra copy to overlay on the RF scene.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def patch(z, do_weld):
    v = z["v"]
    f = z["f"]
    key = z["mapping"] if do_weld else np.arange(len(v))
    if (
        key.shape != (len(v),)
        or key.dtype.kind not in "iu"
        or key.min() < 0
        or key.max() >= len(v)
        or not np.array_equal(key[key], key)
        or not np.array_equal(v[key], v)
        or not np.isfinite(v).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or f.min() < 0
        or f.max() >= len(v)
    ):
        raise ValueError("unsafe mesh or weld")
    keep, idx = np.unique(key[f], return_inverse=True)
    faces = idx.reshape(-1, 3).astype("i4")
    if (np.diff(np.sort(faces, axis=1), axis=1) == 0).any():
        raise ValueError("collapsed face")
    face_meta = {
        k: z[k].astype("i4") for k in ("fid", "body", "facade", "label", "evidence")
    }
    return v[keep], faces, z["vid"][keep].astype("i4"), face_meta


def create(z, edited, scene, selection, source):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    verts, faces, orig, meta = patch(z, edited)
    mesh = bpy.data.meshes.new("Survey")
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()
    if mesh.validate(verbose=True, clean_customdata=False):
        raise ValueError("automatic mesh correction refused")
    obj = bpy.data.objects.new("Building and incident faces", mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.scale_length = 1.0
    obj["source_sha256"] = source
    obj["operation"] = "index_weld" if edited else "identity"
    for name, col in (
        ("neighbour", (0.09, 0.125, 0.16)),
        ("building", (0.85, 0.75, 0.58)),
        ("facade", (0.37, 0.62, 0.74)),
    ):
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*col, 1.0)
        mesh.materials.append(mat)
    mesh.polygons.foreach_set(
        "material_index",
        np.ascontiguousarray(meta["body"] * (1 + meta["facade"]), "i4"),
    )
    for name, vec in dict(vid=orig, **meta).items():
        at = mesh.attributes.new(
            "src_" + name, "INT", "POINT" if name == "vid" else "FACE"
        )
        at.data.foreach_set("value", np.ascontiguousarray(vec, "i4"))
    # Explicit electromagnetic metadata, no literal second wall.
    obj["wall_material"] = selection["material"]
    obj["wall_thickness_m"] = selection["thickness_m"]
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.context.view_layer.update()
    if "FINISHED" not in bpy.ops.wm.save_as_mainfile(
        filepath=str(scene), compress=True
    ):
        raise IOError(scene)


def read(scene, file):
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(scene), load_ui=False, use_scripts=False)
    (obj,) = bpy.context.scene.objects
    mesh = obj.data
    if (
        obj.type != "MESH"
        or obj.modifiers
        or mesh.shape_keys
        or len(mesh.loops) != 3 * len(mesh.polygons)
        or bpy.context.scene.unit_settings.scale_length != 1
        or not np.array_equal(np.asarray(obj.matrix_world), np.eye(4))
    ):
        raise ValueError("unexpected scene changes")

    def arr(tab, key, dtype="i4", n=1):
        buf = np.empty(len(tab) * n, dtype)
        tab.foreach_get(key, buf)
        return buf.reshape(-1, n) if n > 1 else buf

    if not (arr(mesh.polygons, "loop_total") == 3).all():
        raise ValueError("not triangles")
    v = arr(mesh.vertices, "co", "f", 3)
    f = arr(mesh.loops, "vertex_index").reshape(-1, 3)
    attrs = {
        k: arr(mesh.attributes["src_" + k].data, "value")
        for k in ("fid", "vid", "body", "facade", "label", "evidence")
    }
    np.savez_compressed(
        file,
        v=v,
        f=f,
        material_index=arr(mesh.polygons, "material_index"),
        normal=arr(mesh.polygons, "normal", "f", 3),
        **attrs,
    )
    return dict(
        vertices=len(v),
        triangles=len(f),
        operation=obj["operation"],
        source=obj["source_sha256"],
        material=obj["wall_material"],
        thickness_m=obj["wall_thickness_m"],
        blend=sha(scene),
        arrays=sha(file),
    )


def run(root, folder, out):
    import bpy

    start = time.monotonic()
    record = json.loads((folder / "survey.json").read_text())
    src = folder / "source.npz"
    radio = root / "rf2/scene.json"
    rf = json.loads(radio.read_text())
    if (
        record["source"] != sha(src)
        or record["product"] != sha(root / "product/manifest.json")
        or record["binding"] != rf["binding"]
    ):
        raise ValueError("source mismatch")
    mats = {
        rf["scenarios"]["baseline"]["objects"][k]["material"]
        for k in ("building", "facade")
    }
    (mat,) = mats
    sel = dict(material=mat, thickness_m=rf["spec"]["materials"][mat]["thickness_m"])
    if not 0 < sel["thickness_m"] < np.inf:
        raise ValueError("invalid effective thickness")
    out.mkdir(exist_ok=False, parents=True)
    with np.load(src) as pack:
        z = dict(pack)
    evidence = {}
    for key in ("checkpoint", "candidate"):
        path = out / (key + ".blend")
        create(z, key == "candidate", path, sel, record["source"])
        evidence[key] = read(path, out / (key + ".npz"))
        print(key, evidence[key], flush=True)
    data = dict(
        blender=bpy.app.version_string,
        steps=evidence,
        rf=sha(radio),
        survey=sha(folder / "survey.json"),
        code=sha(Path(__file__)),
        elapsed_s=time.monotonic() - start,
    )
    (out / "trial.json").write_text(
        json.dumps(data, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["root", "folder", "out"]:
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args(sys.argv[1 + sys.argv.index("--") :])))
