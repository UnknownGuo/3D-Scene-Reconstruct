"""Cold-load verification against the frozen RT and its terrain partition map."""
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import bpy
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), os.environ["STAGE2_RT_MODULES"]]
from model_contract import (LABELS, SHARP_ANGLE_DEG, attribute, dump_json, evidence_colors, file_hash,
                            get, record, regular_colors, require, stats, terrain_items, terrain_views)
from rtmodel import FACETS, digest, readmesh


def geometry(obj, vertices, faces, attrs, smoothing=None):
    mesh = obj.data
    require(len(mesh.vertices) == len(vertices) and len(mesh.loops) == 3 * len(faces)
            and len(mesh.polygons) == len(faces), (obj.name, "geometry counts"))
    require(np.array_equal(get(mesh.loops, "vertex_index", np.int32).reshape(-1, 3), faces),
            (obj.name, "triangle indices"))
    require(np.array_equal(get(mesh.polygons, "loop_start", np.int32),
                           np.arange(0, 3 * len(faces), 3, dtype=np.int32)), (obj.name, "triangles"))
    max_error = 0.0
    points = get(mesh.vertices, "co", np.float32, 3)
    transform = np.array(obj.matrix_world)
    for start in range(0, len(points), 80_000):
        section = slice(start, start + 80_000)
        local = points[section] @ transform[:3, :3].T + transform[:3, 3]
        delta = np.linalg.norm(local - vertices[section], axis=1)
        max_error = max(max_error, float(np.max(delta)))
    require(max_error < 0.0005, (obj.name, "vertex deviation m", max_error))
    for name, field in LABELS.items():
        require(np.array_equal(attribute(mesh, name), attrs[field]), (obj.name, name))
    smooth = get(mesh.polygons, "use_smooth", np.bool_)
    require((not smooth.any()) if smoothing is None else np.array_equal(smooth, smoothing),
            (obj.name, "unexpected smooth faces"))
    return max_error


def verify_terrain(ground, evidence, manifest, atlas, rt):
    require(ground.data == evidence.data, "terrain data sharing")
    require(np.array_equal(np.array(ground.matrix_world), np.array(evidence.matrix_world)),
            "terrain evidence alignment")
    for obj in (ground, evidence):
        require(json.loads(obj["rt_partitions"]) == terrain_views(manifest), (obj.name, "RT partition IDs"))
    vertices, faces = readmesh(rt / manifest["terrain"]["file"])
    attrs = np.empty(len(faces), FACETS)
    mapped = []
    with np.load(rt / "topology/surface.npz") as archive:
        for name in attrs.dtype.names:
            attrs[name] = archive["groups" if name == "group" else name]
        for item in terrain_items(manifest):
            key = item["id"]
            section_vertices, section_faces = readmesh(rt / item["mesh"])
            indices = archive[key + "_index"]
            face_indices = archive[key + "_faces"]
            require(np.array_equal(vertices[indices], section_vertices)
                    and np.array_equal(indices[section_faces], faces[face_indices]), (key, "terrain patch"))
            begin = item["face_start"]
            require(np.array_equal(atlas[begin:begin + item["faces"]], attrs[face_indices]),
                    (key, "terrain patch face labels"))
            mapped.append(face_indices)
    require(np.array_equal(np.sort(np.concatenate(mapped)), np.arange(len(faces))), "terrain face coverage")
    water = attrs["material"] == manifest["material_names"].index("water")
    deviation = geometry(ground, vertices, faces, attrs, smoothing=~water)
    regular_colors(ground, manifest)
    evidence_colors(evidence)
    sharp = attribute(ground.data, "sharp_edge", "EDGE", "BOOLEAN")
    require(len(sharp) == len(ground.data.edges), "terrain sharp edges")
    ground.data.set_sharp_from_angle(angle=math.radians(SHARP_ANGLE_DEG))
    require(np.array_equal(sharp, attribute(ground.data, "sharp_edge", "EDGE", "BOOLEAN")),
            "persisted sharp edge field changed")
    ground.data.polygons.foreach_set("use_smooth", ~water)
    return {
        "max_vertex_m": deviation, "faces": len(faces), "rt_partitions": len(mapped),
        "sharp_edges": int(sharp.sum()), "smooth_land_faces": int(np.count_nonzero(~water)),
        "flat_water_faces": int(water.sum()), "all_face_labels_match": True,
    }


def verify_edit_isolation(full, edit, evidence, prototypes):
    bpy.context.window.view_layer = bpy.context.scene.view_layers[1]
    tested = set()
    for key, obj in edit.items():
        prototype = obj.get("prototype")
        tag = prototype or obj["kind"]
        if tag in tested:
            continue
        tested.add(tag)
        master = obj.data
        before = tuple(master.vertices[0].co)
        if prototype:
            # Same single-user operation exposed by the data user count in the editor.
            obj.data = master.copy()
            require(obj.data != full[key].data == evidence[key].data == master, (key, "single-user copy"))
        working = obj.data
        working.vertices[0].co.x += 0.125
        require(tuple(working.vertices[0].co) != before, (key, "editable mesh"))
        if prototype:
            require(tuple(master.vertices[0].co) == before, (key, "prototype edit isolation"))
            obj.data = master
            bpy.data.meshes.remove(working)
        else:
            working.vertices[0].co = before
    require(set(prototypes).issubset(tested), "prototype coverage")
    return sorted(tested)


def run(folder):
    rt = folder / "rt"
    manifest = json.loads((rt / "manifest.json").read_text())
    optimization = json.loads((folder / "optimization.json").read_text())
    atlas = np.memmap(rt / "faces.bin", mode="r", dtype=FACETS)
    scene = bpy.context.scene
    require(scene["site"] == manifest["site"] and scene["stage"] == manifest["stage"]
            and scene.unit_settings.scale_length == 1.0, "scene origin and scale")
    require(len(scene.view_layers) == 3 and all(layer.name.startswith("0" + str(i))
            for i, layer in enumerate(scene.view_layers, 1)), "view layers")
    for layer in scene.view_layers:
        layer.update()
    full, edit, evidence = map(record, scene.view_layers)
    items = [item for item in manifest["objects"] if item["kind"] != "terrain"]
    require(set(full) == {"Terrain", *(item["id"] for item in items)}, "display IDs")
    require(set(edit) == set(evidence) == set(manifest["entities"]), "entity IDs")
    require(bpy.context.window.view_layer.name.startswith("01"), "opening display layer")
    require(full["Terrain"] == edit["Terrain"] and full["Terrain"].data.users == 2,
            "single terrain datablock for all layers")
    worst = 0.0
    prototypes = {}
    kinds = Counter()
    for i, item in enumerate(items):
        key = item["id"]
        master, editable, provenance = full[key], edit[key], evidence[key]
        require(master.name == key and master["kind"] == item["kind"]
                and master["physical_material"] == item["material"]
                and master["entity_id"] == item["entity"], ("identity", key))
        require(master.data == editable.data == provenance.data, (key, "data sharing"))
        for instance in (editable, provenance):
            require(np.allclose(np.array(master.matrix_world), np.array(instance.matrix_world),
                                atol=0.00005, rtol=0), (key, "object transforms"))
        parent = manifest["entities"][item["entity"]]["meta"].get("parent")
        if parent and parent != key:
            require(master.parent == full[parent] and editable.parent == edit[parent]
                    and provenance.parent == evidence[parent], (key, "parent transforms"))
        if item["prototype"]:
            prototype = item["prototype"]
            require(all(obj.get("prototype") == prototype for obj in (master, editable, provenance)),
                    (key, "prototype ID"))
            require(prototypes.setdefault(prototype, master.data) == master.data, (key, "prototype mesh"))
        else:
            require(master == editable, (key, "shared base object"))
        begin = item["face_start"]
        attrs = atlas[begin:begin + item["faces"]]
        require(digest(attrs) == item["face_labels_sha256"], (key, "face ledger"))
        vertices, faces = readmesh(rt / item["mesh"])
        worst = max(worst, geometry(master, vertices, faces, attrs))
        regular_colors(master, manifest)
        regular_colors(editable, manifest)
        evidence_colors(provenance)
        kinds[item["kind"]] += 1
        if i % 1000 == 0:
            print("VALIDATED", manifest["site"], i, key, flush=True)
    terrain = verify_terrain(edit["Terrain"], evidence["Terrain"], manifest, atlas, rt)
    worst = max(worst, terrain["max_vertex_m"])
    edits = verify_edit_isolation(full, edit, evidence, prototypes)
    counts = stats(bpy.data.meshes)
    require(all(counts[key] == optimization["after"][key] for key in counts), "datablock counts")
    checksum = file_hash(folder / "model.blend")
    require(checksum == optimization["candidate_blender_sha256"], "candidate SHA-256")
    dump_json(folder / "cold.json", {
        "status": "pass", "blender_version": bpy.app.version_string, "site": manifest["site"],
        "full": len(full), "edit": len(edit), "evidence": len(evidence), "nonterrain_kinds": dict(kinds),
        "terrain": terrain, "vehicle_prototypes": len(prototypes), "checked_edits": edits,
        "max_vertex_m": worst, "model_sha256": checksum, "manifest_sha256": file_hash(rt / "manifest.json"),
        "rt_count": manifest["object_count"],
    })
    print("VERIFIED", manifest["site"], len(full), "objects", len(edits), "edits", worst, "m", flush=True)


run(Path(sys.argv[-1]).resolve())
