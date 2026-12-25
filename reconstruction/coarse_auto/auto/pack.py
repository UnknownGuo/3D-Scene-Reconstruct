"""Standalone Blender writer. Does not open a parent model or read any other directory."""

import json
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

C = bpy.context
D = bpy.data


def linear(hexcode):
    c = np.frombuffer(bytes.fromhex(hexcode), dtype="u1").astype(float) / 255.0
    return tuple(np.where(c < 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)) + (1.0,)


evidence = {
    "observed": "4286ce",
    "inferred": "30a18e",
    "placeholder": "e19a4f",
    "unknown": "aa7bc3",
}


def mesh(code, A, r, mats):
    m = D.meshes.new(code)
    v = np.ascontiguousarray(A[code + "_v"], "f")
    f = np.ascontiguousarray(A[code + "_f"], "i")
    mt = np.ascontiguousarray(A[code + "_mat"], "i")
    m.vertices.add(len(v))
    m.vertices.foreach_set("co", v.ravel())
    m.loops.add(f.size)
    m.loops.foreach_set("vertex_index", f.ravel())
    m.polygons.add(len(f))
    m.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype="i"))
    m.update(calc_edges=True)
    for mm in mats:
        m.materials.append(mm)
    m.polygons.foreach_set("material_index", mt)
    for key in r["attributes"]:
        y = np.ascontiguousarray(A[code + "_" + key], "i")
        at = m.attributes.new("auto_" + key, "INT", "FACE")
        at.data.foreach_set("value", y)
    return m


def about(plan):
    return f"""{plan["title"]} ｜ 自动粗模
内部开发版，局部米制。场景坐标加 offset 可回到本次空三坐标系。
01 浏览含占位和墙脚显示接合。02 切换到电磁包实际几何，去掉占位，恢复原墙脚，未补未知缝。
03 显示揭顶效果。04 只显示原观测面。05 只显示推断。06 只显示浏览占位。07 单看疑似对象。
03 来源着色工作区  蓝 observed，青绿 inferred，橙 placeholder，紫 unknown。
浅绿植被是冠层表面，地表覆盖与高程未知。空白、敞棚和车底空隙不能作为通行或射线畅通的依据。
对象属性 parent_id 对应原始对象；detail_json、frame_ids 对应构建记录和建模帧序号。
地面 auto_cell 为从零开始的行优先格号。每格 0.5 m。auto_grid_code=3 是植被表面类别。
车辆 auto_part 依次为 0 车身，1 后左，2 后右，3 前左，4 前右。复制网格为单用户后可独立修改同款实例。
墙体 .wall 是显示接合，.core 是电磁实体；auto_touches_skirt 表示接触低于原基底的显示面。
未使用任何备用或封存图像。未知边界请读 rt/gaps.json。未标定电磁材料。
"""


def start():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = C.scene
    C.preferences.filepaths.save_version = 0
    p = json.loads(Path("plan.json").read_text())
    s = p["site"]
    U = p["objects"]
    A = np.load("plan.npz")
    assert not len(sc.objects)
    sc.name = "自动粗模 · " + p["title"][:14]
    sc["site"] = s
    sc["units"] = "m"
    sc["offset"] = p["offset"]
    sc["variant"] = p["format"]
    sc["lock"] = p["lock"]
    sc["acceptance"] = "internal development"
    sc["counts"] = json.dumps(p["numbers"])
    D.texts.new("00 使用说明").write(about(p))
    groups = {}
    labels = {
        "wall": "墙体",
        "roof": "屋盖",
        "canopy": "敞棚",
        "column": "立柱",
        "ground": "地面",
        "vehicle": "车辆",
        "tree": "树木",
        "riser": "断差",
        "water": "水面",
        "candidate": "疑似对象",
        "visible_veg": "可见植被",
    }

    def collection(name, layers):
        if name not in groups:
            g = D.collections.new(name)
            sc.collection.children.link(g)
            g["views"] = layers
            groups[name] = g
        else:
            assert list(groups[name]["views"]) == layers
        return groups[name]

    lights = collection("00 机位和日光", list(range(1, len(p["layers"]) + 1)))
    palette = []
    for name, color in p["palette"].items():
        m = D.materials.new(name)
        m.diffuse_color = linear(color)
        m.roughness = 0.72
        palette.append(m)
    db = {}
    for u, d in U.items():
        label = {
            "common": "01",
            "join": "02 接合",
            "core": "03 电磁",
            "display": "04 浏览",
            "candidate": "05",
        }[d["variant"]]
        name = label + " " + labels[d["role"]] + " · " + d["source"]
        q = d["group"]
        g = collection(name, d["layers"])
        if q not in db:
            db[q] = mesh(q, A, p["meshes"][q], palette)
        ob = D.objects.new(u, db[q])
        g.objects.link(ob)
        ob.rotation_mode = "QUATERNION"
        ob.matrix_world = Matrix(d["M"])
        assert ob.name == u
        for k in ("uid", "parent_id", "cls", "role", "source", "status", "variant", "group"):
            ob[k] = d[k]
        ob["site"] = s
        ob.color = linear(evidence[d["source"]])
        ob["em_eligible"] = 2 in d["layers"]
        ob["detail_json"] = json.dumps(d["detail"], ensure_ascii=False)
        ob["frame_ids"] = json.dumps(d["frame_index"])
        if d["variant"] == "join":
            ob["skirt_notice"] = "For radio use the matching .core only"
        if d["source"] == "placeholder":
            ob["permitted_use"] = "display only"
        if d["role"] == "vehicle" and d["detail"].get("wheel_gaps_m"):
            ob["wheel_gap_m"] = d["detail"]["wheel_gaps_m"]
    C.view_layer.update()
    ang, el = np.radians([-29, 49])
    rot = Quaternion((0, 0, 1), float(ang)) @ Quaternion((1, 0, 0), float(np.pi / 2 - el))
    bb = np.array([tuple(o.matrix_world @ Vector(v)) for o in sc.objects for v in o.bound_box])
    R = np.array(rot.to_matrix())
    uv = bb @ R
    extent = np.ptp(uv, axis=0)
    ctr = (uv.min(0) + uv.max(0)) * 0.5 @ R.T
    wide = max(extent[0], extent[1] * 1.60) * 1.07
    camera = D.cameras.new("总览 · 正交")
    camera.type = "ORTHO"
    camera.ortho_scale = float(wide)
    camera.clip_end = max(2600.0, float(wide * 4))
    eye = D.objects.new("同机位", camera)
    lights.objects.link(eye)
    sc.camera = eye
    eye.rotation_mode = "QUATERNION"
    eye.rotation_quaternion = rot
    eye.location = Vector(ctr) + rot @ Vector((0, 0, max(600.0, float(wide * 1.45))))
    sun = D.lights.new("日光", "SUN")
    sun.energy = 2.65
    sun.angle = 0.12
    so = D.objects.new("日光", sun)
    lights.objects.link(so)
    so.rotation_euler = Vector((0.31, 0.65, -1)).to_track_quat("-Z", "Y").to_euler()
    so.location = eye.location
    for o in [so, eye]:
        o.hide_select = True
        o["uid"] = o.name
        o["role"] = "camera"
    sc.world = D.worlds.new("漫射天光")
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.90, 0.94, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 0.72
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 8
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 2
    sc.render.resolution_x = 1800
    sc.render.resolution_y = 1125
    sc.render.resolution_percentage = 100
    sc.render.filepath = "//render-" + s + "-"
    sc.render.image_settings.file_format = "PNG"
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 1
    sc.view_settings.view_transform = "Standard"
    work = [C.window.workspace] + [
        ws
        for ws in D.workspaces
        if ws != C.window.workspace
        and any(ar.type == "VIEW_3D" for screen in ws.screens for ar in screen.areas)
    ]
    assert len(work) >= 3

    def editspace(v, idx):
        v.use_local_collections = False
        v.show_gizmo = idx == 1
        v.overlay.show_overlays = idx == 1
        v.overlay.show_floor = False
        v.overlay.show_axis_x = False
        v.overlay.show_axis_y = False
        v.overlay.show_cursor = False
        v.overlay.show_extras = False
        v.overlay.show_relationship_lines = False
        v.clip_start = 0.035
        v.clip_end = max(2600.0, float(wide * 4))
        v.lens = 50
        rv = v.region_3d
        rv.view_perspective = "ORTHO"
        rv.view_location = Vector(ctr)
        rv.view_rotation = rot
        rv.view_distance = float(wide * 0.754)
        sh = v.shading
        sh.type = "SOLID"
        sh.light = "STUDIO"
        sh.studio_light = "paint.sl"
        sh.color_type = "OBJECT" if idx == 2 else "MATERIAL"
        sh.show_object_outline = idx == 1
        sh.show_cavity = idx == 0
        sh.cavity_type = "BOTH"
        sh.curvature_ridge_factor = 0.58
        sh.curvature_valley_factor = 0.85
        sh.show_specular_highlight = False
        sh.show_shadows = False
        sh.background_type = "VIEWPORT"
        sh.background_color = (0.88, 0.91, 0.95)

    for i, ws in enumerate(work):
        if i < 3:
            ws.name = ["01 模型浏览", "02 部件编辑", "03 来源着色"][i]
        for screen in ws.screens:
            for ar in screen.areas:
                if ar.type == "VIEW_3D":
                    editspace(ar.spaces.active, i)

    for j, n in enumerate(p["layers"], 1):
        vl = sc.view_layers[0] if j == 1 else sc.view_layers.new(n)
        vl.name = n
        vl.use = j == 1
        for lc in vl.layer_collection.children:
            lc.exclude = j not in lc.collection["views"]
        vl.update()
        vl.objects.active = None
        for o in vl.objects:
            o.select_set(False, view_layer=vl)
        assert {o["uid"] for o in vl.objects if o.type == "MESH"} == {
            u for u, d in U.items() if j in d["layers"]
        }, n
    C.window.view_layer = sc.view_layers[0]
    C.view_layer.update()
    out = Path("model.blend").resolve()
    bpy.ops.wm.save_as_mainfile(
        filepath=str(out), check_existing=False, compress=True, relative_remap=False
    )
    print(
        "PACKED",
        s,
        out.stat().st_size,
        len(U),
        [len(v.objects) - 2 for v in sc.view_layers],
        flush=True,
    )


start()
