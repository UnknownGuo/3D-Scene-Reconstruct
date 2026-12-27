"""Deduplicate the frozen Blender display while retaining its exact RT terrain and assets."""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_contract import (LABELS, SHARP_ANGLE_DEG, attribute, dump_json, evidence_colors, file_hash,
                            get, record, regular_colors, require, stats, terrain_items, terrain_views)


def duplicate_mesh(original, copy):
    require(tuple(original.materials) == tuple(copy.materials)
            and len(original.polygons) == len(copy.polygons), (original.name, copy.name, "mesh layout"))
    for elements, field, dtype, width in (
        ("vertices", "co", np.float32, 3), ("edges", "vertices", np.int32, 2),
        ("loops", "vertex_index", np.int32, 1), ("polygons", "loop_start", np.int32, 1),
        ("polygons", "material_index", np.int32, 1), ("polygons", "use_smooth", np.bool_, 1),
    ):
        same = np.array_equal(
            get(getattr(original, elements), field, dtype, width),
            get(getattr(copy, elements), field, dtype, width),
        )
        require(same, (original.name, copy.name, elements, field))
    for name in LABELS:
        require(np.array_equal(attribute(original, name), attribute(copy, name)),
                (original.name, copy.name, name))


def detach_duplicate(obj):
    mesh = obj.data
    require(mesh.users == 1, (obj.name, "unexpected shared terrain patch"))
    bpy.data.objects.remove(obj, do_unlink=True)
    require(mesh.users == 0, (mesh.name, "unexpected terrain mesh user"))
    bpy.data.meshes.remove(mesh)


def simplify(candidate):
    rt = candidate / "rt"
    manifest = json.loads((rt / "manifest.json").read_text())
    scene = bpy.context.scene
    require(scene["site"] == manifest["site"] and len(scene.view_layers) == 3, "wrong source scene")
    for layer in scene.view_layers:
        layer.update()
    full, edit, evidence = map(record, scene.view_layers)
    patches = terrain_items(manifest)
    require(set(full) == {item["id"] for item in manifest["objects"]}, "wrong source inventory")
    require(set(edit) == set(evidence) == set(manifest["entities"]), "wrong edit inventory")
    source = Path(bpy.data.filepath)
    before = stats(bpy.data.meshes)
    before["bytes"] = source.stat().st_size
    terrain = edit["Terrain"]
    proof = terrain_views(manifest)
    terrain["rt_partitions"] = json.dumps(proof, ensure_ascii=False, sort_keys=True)
    terrain["group_ledger"] = "//rt/topology/surface.npz"
    terrain["source_role"] = 0
    evidence["Terrain"]["rt_partitions"] = terrain["rt_partitions"]
    terrain_mesh = terrain.data
    evidence_colors(evidence["Terrain"])
    regular_colors(terrain, manifest)
    require(terrain_mesh == evidence["Terrain"].data, "master terrain not shared")
    terrain_faces_removed = sum(len(full[item["id"]].data.polygons) for item in patches)
    target = scene.collection.children["00 ｜ 两层共用实体"]
    terrain_collection = bpy.data.collections.new("00 · 地形与水面")
    target.children.link(terrain_collection)
    for old_collection in list(terrain.users_collection):
        old_collection.objects.unlink(terrain)
    terrain_collection.objects.link(terrain)
    for item in patches:
        detach_duplicate(full[item["id"]])
    require(terrain_faces_removed == len(terrain_mesh.polygons), "terrain partition face counts")
    water = attribute(terrain_mesh, "radio_class") == manifest["material_names"].index("water")
    # Blender sets every face smooth during this sharp-edge operation.
    terrain_mesh.set_sharp_from_angle(angle=math.radians(SHARP_ANGLE_DEG))
    terrain_mesh.polygons.foreach_set("use_smooth", ~water)
    terrain_mesh.update()
    require(np.array_equal(get(terrain_mesh.polygons, "use_smooth", np.bool_), ~water),
            "water shading after edge marking")
    duplicate_faces = 0
    merged_parts = 0
    prototypes = set()
    for item in manifest["objects"]:
        if not item["prototype"]:
            continue
        require(item["kind"] == "vehicle", ("unclassified prototype", item["id"]))
        key = item["id"]
        base, editable, provenance = full[key], edit[key], evidence[key]
        master, duplicate = base.data, editable.data
        require(master != duplicate and duplicate == provenance.data and duplicate.users == 2,
                (key, "unexpected vehicle data sharing"))
        duplicate_mesh(master, duplicate)
        overrides = tuple((slot.link, slot.material) for slot in provenance.material_slots)
        editable.data = master
        provenance.data = master
        for slot, (link, material) in zip(provenance.material_slots, overrides, strict=True):
            slot.link, slot.material = link, material
        evidence_colors(provenance)
        duplicate_faces += len(duplicate.polygons)
        require(duplicate.users == 0, (key, "unexpected vehicle mesh user"))
        bpy.data.meshes.remove(duplicate)
        merged_parts += 1
        prototypes.add(item["prototype"])
    editor = bpy.data.texts["00 阅读说明.txt"]
    text = editor.as_string()
    text = text.replace(
        "01 完整浏览对齐 rt/manifest.json 中全部形状，车辆组件共享同型原型。地面按物性分组，边界位置完全重合。",
        "01 完整浏览使用按面分配物性材质的一张焊接地形。RT 按材质保存的各分片 ID 见 Terrain 的 rt_partitions 属性，"
        "分片面索引见 rt/topology/surface.npz。RT 文件独立读取。",
    ).replace(
        "02 对象工程编辑使用单张焊接地形 Terrain，车辆可独立修改，每只轮胎跟随车身。编辑副本不会自动写回已导出的 RT 包或共用车模。",
        "02 对象工程编辑与浏览共用 Terrain 网格。每辆车可独立移动，轮胎跟随车身。修改某辆车的网格前，"
        "在对象模式先把其网格数据设为单一用户，可点数据名称旁的用户计数。修改 Blender 数据不会写回 RT 包。",
    )
    editor.clear()
    editor.write(text)
    bpy.context.preferences.filepaths.save_version = 0
    output = candidate / "model.blend"
    require(not output.exists(), ("candidate already exists", str(output)))
    result = bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True)
    require("FINISHED" in result, "save did not finish")
    after = stats(bpy.data.meshes)
    after["bytes"] = output.stat().st_size
    require(after["faces"] == before["faces"] - terrain_faces_removed - duplicate_faces, "face accounting")
    dump_json(candidate / "optimization.json", {
        "site": scene["site"], "source_blender_sha256": file_hash(source),
        "candidate_blender_sha256": file_hash(output), "before": before, "after": after,
        "terrain_faces_deduplicated": terrain_faces_removed,
        "vehicle_faces_deduplicated": duplicate_faces,
        "vehicle_parts_reused": merged_parts, "vehicle_prototypes": len(prototypes),
        "vehicle_assemblies_reused": len({
            item["id"] for item in manifest["objects"] if item["prototype"]
            and not manifest["entities"][item["entity"]]["meta"].get("parent")
        }),
        "terrain_sharp_angle_deg": SHARP_ANGLE_DEG,
        "terrain_smooth_land_faces": int(np.count_nonzero(~water)),
        "terrain_flat_water_faces": int(np.count_nonzero(water)),
        "terrain_sharp_edges": int(np.count_nonzero(attribute(terrain_mesh, "sharp_edge", "EDGE", "BOOLEAN"))),
    })
    print("SAVED", scene["site"], before, after, flush=True)


simplify(Path(sys.argv[-1]).resolve())
