"""Shared Blender routines for the Stage 2 display candidate."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

LABELS = {
    "source_code": "evidence",
    "region_id": "group",
    "radio_class": "material",
    "surface_role": "role",
}
SHARP_ANGLE_DEG = 30.0


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def get(elements, field, dtype, width=1):
    values = np.empty(len(elements) * width, dtype=dtype)
    if len(values):
        elements.foreach_get(field, values)
    return values if width == 1 else values.reshape(-1, width)


def record(view_layer):
    meshes = [obj for obj in view_layer.objects if obj.type == "MESH"]
    items = {obj["stable_id"]: obj for obj in meshes}
    require(len(meshes) == len(items), ("duplicate stable id", view_layer.name))
    return items


def stats(meshes):
    meshes = list(meshes)
    return {
        "meshes": len(meshes),
        "vertices": sum(len(mesh.vertices) for mesh in meshes),
        "faces": sum(len(mesh.polygons) for mesh in meshes),
    }


def attribute(mesh, name, domain="FACE", data_type="INT"):
    value = mesh.attributes.get(name)
    require(value is not None and value.domain == domain and value.data_type == data_type,
            (mesh.name, name, domain, data_type))
    return get(value.data, "value", np.int32 if data_type == "INT" else np.bool_)


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dump_json(out, result):
    out = Path(out)
    pending = out.with_suffix(out.suffix + ".tmp")
    pending.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    os.replace(pending, out)


def terrain_items(manifest):
    return [item for item in manifest["objects"] if item["kind"] == "terrain"]


def terrain_views(manifest):
    return {
        item["id"]: {"material": item["material"], "faces": item["faces"]}
        for item in terrain_items(manifest)
    }


def regular_colors(obj, manifest):
    mesh = obj.data
    slots = get(mesh.polygons, "material_index", np.int32)
    materials = [slot.material for slot in obj.material_slots]
    require(all(item and "radio_material" in item for item in materials), (obj.name, "display slots"))
    radio_codes = np.array([
        manifest["material_names"].index(item["radio_material"].removeprefix("field_"))
        for item in materials
    ], dtype=np.int32)
    source_codes = np.array([item["evidence_code"] for item in materials], dtype=np.int32)
    require(np.array_equal(radio_codes[slots], attribute(mesh, "radio_class")), (obj.name, "material color"))
    require(np.array_equal(source_codes[slots], attribute(mesh, "source_code")), (obj.name, "evidence color"))


def evidence_colors(obj):
    indices = get(obj.data.polygons, "material_index", np.int32)
    materials = [slot.material for slot in obj.material_slots]
    require(all(slot.link == "OBJECT" for slot in obj.material_slots), (obj.name, "source override"))
    require(all(material and material.name.startswith("来源 ") for material in materials), (obj.name, "source material"))
    codes = np.array([int(material.name.split(" ")[1]) for material in materials], dtype=np.int32)
    require(np.array_equal(codes[indices], attribute(obj.data, "source_code")), (obj.name, "source colors"))
