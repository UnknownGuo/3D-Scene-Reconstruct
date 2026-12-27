"""Generate a real saved/read-back coarse scene for the disposable check_lod22 fixtures.

Run under factory-startup Blender with -- ROOT. The caller seals the resulting batch.
No production assets, cameras or images are loaded.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _template(root, assembly):
    """Recover a single local vehicle mesh from the identity-rotation fixture instance."""
    with np.load(assembly / "render.npz") as data:
        f = data["V001_f"]
        index = list(data["id"]).index("V001")
        world = data["xyz"][data["index"] == index]
        matrix = data["V001_matrix"]
        if not np.array_equal(matrix[:3, :3], np.eye(3)):
            raise ValueError("expected reference vehicle orientation")
        v = np.empty((f.max() + 1, 3), "f")
        v[f] = world - matrix[:3, 3]
        names = np.empty(len(v), dtype="U6")
        names[f] = np.asarray(["body", "wheel1", "wheel2", "wheel3", "wheel4"])[data["V001_parts"]][
            :, None
        ]
    asset = root / "assets/vehicles/sedan.npz"
    asset.parent.mkdir(parents=True, exist_ok=True)
    contacts = np.asarray([[x, y, 0.0] for x in (-1.0, 1.0) for y in (-0.65, 0.65)])
    with asset.open("xb") as out:
        np.savez(out, v=v, f=f, names=names, contacts=contacts)
    return asset


def _style(root, bpy):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    layers = [f"{i:02d} layer" for i in range(1, 12)]
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1
    for name in layers:
        scene.collection.children.link(bpy.data.collections.new(name))
    return SimpleNamespace(
        P=root,
        G=layers,
        C=bpy.context,
        bpy=bpy,
        pal=[(i, i, i) for i in range(8)],
        evidence=lambda _: [0.5] * 4,
        mat=lambda: [bpy.data.materials.new(f"{i:02}") for i in range(8)],
    )


def build(root):
    folder = Path(__file__).resolve().parent
    sys.path[:0] = [str(folder), str(folder.parent / "src/v5p")]
    import bpy

    from scene_pipeline.delivery.artifacts import digest, read, set_metadata, verified_inventory
    from scene_pipeline.delivery.reader import contact_errors, inspect_geometry
    from scene_pipeline.delivery.writer import SceneWriter

    assembly = root / "assembly"
    scene = assembly / "Scene.blend"
    if scene.is_symlink() or scene.read_bytes() != b"synthetic hash target":
        raise ValueError("expected an unused synthetic fixture")
    rows = read(assembly / "inventory.json")
    structure = read(root / "structure.json")
    if not structure["applied"] or structure["old_scene"] != digest(scene):
        raise ValueError("expected original synthetic parent")
    asset = _template(root, assembly)
    for row in rows:
        if row["cls"] == "tree":
            row.update(radii=[1.0] * 12, parent_patch=1)
        if row["cls"] == "vehicle":
            row.update(yaw=0, asset=digest(asset))
    _save(assembly / "inventory.json", rows)
    inventory_sha = digest(assembly / "inventory.json")
    _save(assembly / "coarse.json", dict(read(assembly / "coarse.json"), inventory=inventory_sha))
    _save(assembly / "camera.json", {"chosen": {"bearing": 0.0, "elevation": 45.0}})
    style = _style(root, bpy)
    site = read(root / "source.json")["key"]
    set_metadata(bpy.context.scene, site, root.name, assembly, root)
    writer = SceneWriter(style)
    with np.load(assembly / "land.npz") as data:
        writer.add_surface(dict(data))
    with np.load(assembly / "solids.npz") as solids:
        writer.add_solids(rows, solids)
    bpy.context.view_layer.update()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(scene))
    before = digest(scene)
    bpy.ops.wm.open_mainfile(filepath=str(scene))
    bpy.context.view_layer.update()
    inventory, allowed = verified_inventory(bpy.context.scene, assembly)
    cast, _, stats, views, failures = inspect_geometry(style, assembly, inventory, allowed)
    wheels, missing, unsupported = contact_errors(style, inventory, cast)
    if failures or before != digest(scene):
        raise ValueError(("synthetic geometry check", failures))
    _save(
        assembly / "qa.json",
        {
            "scope": "synthetic geometry readback",
            "sha": before,
            "size": scene.stat().st_size,
            "objects": len(bpy.context.scene.objects),
            "errors": failures,
            "faces": stats,
            "summary": views,
            "contact": wheels,
            "missing": missing,
            "tree_base_open_or_gt40": unsupported,
        },
    )
    _save(root / "structure.json", dict(structure, output_inventory=inventory_sha))
    print("Reopened synthetic coarse scene", site, root.name, dict(views), flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[sys.argv.index("--") + 1]).resolve(strict=True))
