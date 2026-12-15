"""Native Blender instance browser with a complete geometry read-back.

Run Blender with --background --factory-startup --disable-autoexec
--python-exit-code 1 --python scratch/m3/qa/instance_blend.py --
<mesh product parent> <L1|L2|street|A_draft> <output.blend>.
No external texture paths, startup scripts or custom add-ons are embedded.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import instance_scene as scene_io
else:
    from scratch.m3.qa import instance_scene as scene_io


def linear(hex_color):
    srgb = np.array(list(bytes.fromhex(hex_color)), float) / 255.0
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def collection(scene, name):
    import bpy

    group = bpy.data.collections.new(name)
    scene.collection.children.link(group)
    return group


def create_material(name, color):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*linear(color), 1.0)
    mat.roughness = 0.79
    mat.metallic = 0.0
    return mat


def write_object(tag, code, ix, v, f, q, folders, matlib, opts):
    import bpy

    kind, index, color = scene_io.key_style(code, opts)
    if kind == "C":
        title = [
            "未判定",
            "建筑 · 未分栋",
            "道路与铺装",
            "树木灌丛",
            "草地",
            "裸土",
            "水面",
            "车辆 · 未分组",
        ][index]
        name = f"{tag}.C{index}  {title}"
    else:
        name = (
            f"{tag}.B{index:02}  楼栋"
            if kind == "B"
            else f"{tag}.V{index:03}  车辆候选"
        )
    vs, inv = np.unique(f[ix].ravel(), return_inverse=True)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(vs))
    mesh.vertices.foreach_set("co", np.ascontiguousarray(v[vs].ravel(), "f"))
    mesh.loops.add(3 * len(ix))
    mesh.loops.foreach_set("vertex_index", np.ascontiguousarray(inv.ravel(), "i4"))
    mesh.polygons.add(len(ix))
    mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * len(ix), 3, dtype="i4"))
    mesh.update(calc_edges=True)
    for attr, domain, vec in (
        ("source_face", "FACE", ix),
        ("source_vertex", "POINT", vs),
        ("evidence", "FACE", q["evidence_type"][ix]),
    ):
        a = mesh.attributes.new(attr, "INT", domain)
        a.data.foreach_set("value", np.ascontiguousarray(vec, "i4"))
    class_id = int(q["label_id"][ix[0]])
    if color != opts["semantic"][class_id]:
        raise ValueError("wrong group colour")
    if color not in matlib:
        matlib[color] = create_material(
            f"{class_id:02}  " + opts["class_names"][class_id], color
        )
    mesh.materials.append(matlib[color])
    obj = bpy.data.objects.new(name, mesh)
    folders[kind].objects.link(obj)
    obj.color = matlib[color].diffuse_color
    obj["macro_id"] = int(q["label_id"][ix[0]])
    obj["building_id"] = index if kind == "B" else 0
    obj["vehicle_candidate_id"] = index if kind == "V" else 0
    obj["group_code"] = code
    obj["observed_faces"] = int((q["evidence_type"][ix] == 1).sum())
    obj["inferred_faces"] = int((q["evidence_type"][ix] == 2).sum())
    obj["unknown_faces"] = int((q["evidence_type"][ix] == 0).sum())
    return obj


def cameras(scene, folder, frames):
    import bpy
    from mathutils import Matrix, Vector

    for j, frame in enumerate(frames):
        key, x, y, z, w, h, az, el, pix, *_ = frame
        data = bpy.data.cameras.new(key)
        data.type = "ORTHO"
        data.ortho_scale = w
        data.clip_start = 0.1
        data.clip_end = 2400.0
        data.passepartout_alpha = 1.0
        name = ("正交顶视" if el == 90 else "斜视") + "  " + key
        obj = bpy.data.objects.new(f"{j + 1:02}  {name}", data)
        folder.objects.link(obj)
        axes = scene_io.basis(az, el)
        obj.location = Vector((x, y, z)) + 600.0 * Vector(axes[2])
        obj.rotation_euler = Matrix(axes.T.tolist()).to_euler()
        if not j:
            scene.camera = obj
            scene.render.resolution_x = pix
            scene.render.resolution_y = round(pix * h / w)
            scene.render.resolution_percentage = 100


def style(scene, frames, opts):
    import bpy

    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("无网格覆盖")
    scene.render.dither_intensity = 0.0
    scene.display.render_aa = "OFF"
    scene.display.viewport_aa = "OFF"
    scene.world.color = linear(opts["empty"])

    def apply(sh):
        sh.light = "FLAT"
        sh.color_type = "MATERIAL"
        sh.show_specular_highlight = False
        sh.show_cavity = False
        sh.show_shadows = False
        sh.show_object_outline = False
        sh.background_type = "WORLD"

    apply(scene.display.shading)
    first = frames[0]
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            space.clip_start = 0.12
            space.clip_end = 3000
            space.shading.type = "SOLID"
            apply(space.shading)
            space.overlay.show_floor = False
            space.overlay.show_cursor = False
            space.overlay.show_axis_x = False
            space.overlay.show_axis_y = False
            space.overlay.show_extras = False
            space.overlay.show_object_origins = False
            space.overlay.show_relationship_lines = False
            space.region_3d.view_location = tuple(first[1:4])
            space.region_3d.view_distance = first[4] * 0.78
            space.region_3d.view_rotation = scene.camera.rotation_euler.to_quaternion()
            space.region_3d.view_perspective = "CAMERA"
            space.region_3d.view_camera_zoom = 20


def readback(path, v, f, q, group, sel, opts):
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=True, use_scripts=False)
    check = verify_mesh(bpy.context.scene, v, f, q, group, sel, opts)
    check.update(sha256=scene_io.sha(path), size_bytes=path.stat().st_size)
    return check


def verify_mesh(scene, v, f, q, group, sel, opts, parents=None):
    if scene.camera is None or scene.camera.data.type != "ORTHO":
        raise ValueError("missing orthographic view")
    display = scene.display.shading
    if (
        display.light != "FLAT"
        or display.show_cavity
        or display.show_shadows
        or display.show_object_outline
    ):
        raise ValueError("shaded display")
    material_by_class = {}
    seen = np.zeros(len(f), bool)
    count = dict(B=0, V=0, C=0)
    checked = 0
    for obj in scene.objects:
        if obj.type == "CAMERA":
            continue
        m = obj.data
        code = obj["group_code"]
        kind, index, color = scene_io.key_style(code, opts)
        count[kind] += 1
        cid = obj["macro_id"]
        if (
            color != opts["semantic"][cid]
            or material_by_class.setdefault(cid, obj.active_material.name)
            != obj.active_material.name
        ):
            raise ValueError("mixed materials within class")
        if (
            obj.type != "MESH"
            or obj.modifiers
            or len(m.loops) != 3 * len(m.polygons)
            or not np.array_equal(np.asarray(obj.matrix_world), np.eye(4))
            or not np.allclose(obj.active_material.diffuse_color[:3], linear(color))
            or obj["building_id"] != (index if kind == "B" else 0)
            or obj["vehicle_candidate_id"] != (index if kind == "V" else 0)
        ):
            raise ValueError("geometry or material drift")

        def read(table, key, dtype="i4", n=1):
            buf = np.empty(len(table) * n, dtype)
            table.foreach_get(key, buf)
            return buf.reshape(-1, n) if n > 1 else buf

        def ids(name):
            return read(m.attributes[name].data, "value")

        ix = ids("source_face" if parents is None else "preview_face")
        vi = ids("source_vertex" if parents is None else "preview_vertex")
        if (
            np.any(ix < 0)
            or np.any(ix >= len(f))
            or np.any(vi < 0)
            or np.any(vi >= len(v))
        ):
            raise ValueError("index out of range")
        if parents is not None and not np.array_equal(ids("parent_face"), parents[ix]):
            raise ValueError("invalid preview provenance")
        if (
            not (read(m.polygons, "loop_total") == 3).all()
            or (np.diff(ix) <= 0).any()
            or seen[ix].any()
            or not (group[ix] == code).all()
            or not np.all(q["label_id"][ix] == obj["macro_id"])
            or not np.array_equal(ids("evidence"), q["evidence_type"][ix])
            or not np.array_equal(
                vi[read(m.loops, "vertex_index").reshape(-1, 3)], f[ix]
            )
            or not np.array_equal(read(m.vertices, "co", "f", 3), v[vi])
        ):
            raise ValueError("invalid triangle order, labels, evidence or coordinates")
        seen[ix] = True
        checked += len(ix)
    if checked != int(sel.sum()) or not np.array_equal(seen, sel):
        raise ValueError("missing or duplicated surface")
    return dict(
        buildings=count["B"],
        vehicle_candidates=count["V"],
        other_layers=count["C"],
        triangles=checked,
        class_materials=material_by_class,
        source_triangles=len(f),
        camera=scene.camera.name,
    )


def run(root, view, out):
    import bpy

    if out.exists() or out.suffix != ".blend":
        raise ValueError("new blend file required")
    start = time.monotonic()
    opts = scene_io.options()
    frames = opts["frames"][view]
    v, f, q, digest = scene_io.load_product(root)
    meta = json.loads((root / "product/manifest.json").read_text())
    draft = meta.get("phase") == "layout_draft_only"
    if draft != (view == "A_draft"):
        raise ValueError("draft must stay separate from the accepted scene")
    group = scene_io.grouping(q)
    crop = view == "street"
    sel = scene_io.crop(v, f, frames[0], pad=6.0) if crop else np.ones(len(f), bool)
    tag = "L2" if crop else view
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = tag + "   七类语义  /  " + ("街道局部" if crop else "样区全网格")
    if draft:
        scene.name = "全 A 早期粗模 · 仅预览"
    scene["manifest_sha256"] = digest
    scene["display_scope"] = view
    scene["readme"] = (
        "COLMAP | 米 | 楼栋及车辆候选按原记录分组。同类同色，黑色为未判定，白色为无网格。车辆候选不代表已核实车辆数。"
    )
    scene["evidence"] = "0 unknown, 1 observed, 2 inferred"
    folders = {
        k: collection(scene, name)
        for k, name in [
            ("B", "01   楼栋实例"),
            ("V", "02   车辆候选"),
            ("C", "03   环境与未分组面"),
        ]
    }
    cameras(scene, collection(scene, "04   视角"), frames)
    style(scene, frames, opts)
    materials = {}
    for code, ids in scene_io.parts(group, sel):
        write_object(tag, code, ids, v, f, q, folders, materials, opts)
    bpy.context.view_layer.update()
    if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True):
        raise IOError(out)
    check = readback(out, v, f, q, group, sel, opts)
    check.update(
        blender=bpy.app.version_string,
        seconds=time.monotonic() - start,
        view=view,
        reader=scene_io.sha(Path(scene_io.__file__)),
        settings=scene_io.sha(Path(scene_io.__file__).with_suffix(".json")),
        palette=opts["semantic"],
        code=scene_io.sha(Path(__file__)),
        manifest=digest,
    )
    out.with_suffix(".json").write_text(
        json.dumps(check, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )
    print(check, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("view", choices=["street", "L1", "L2", "A_draft"])
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args(sys.argv[sys.argv.index("--") + 1 :])))
