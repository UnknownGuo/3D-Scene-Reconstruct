"""A self-contained, light, solid-colour .blend with independent objects and instanced vehicle geometry."""

import hashlib
import json
import os
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lin(v):
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


config = Path(os.environ.get("SCENE_CONFIG", "configs/area_A.json")).resolve()
cfg = read(config)
id0 = cfg["id"]
s = Path(os.environ.get("SCENE_WORK", "work")) / id0
out = Path(os.environ.get("SCENE_OUT", "products")) / id0
out.mkdir(exist_ok=True, parents=True)
lib = Path(os.path.expandvars(cfg["library"])).expanduser()
lib = lib if lib.is_absolute() else config.parent / lib
ev = read(s / "evidence.json")
view = read(s / "view.json")
ensure_config = digest(config) == ev["config"]
if not ensure_config:
    raise RuntimeError("scene inputs changed; rebuild required")
grid = ev["grid"]
z0 = float(np.nanmedian(np.load(s / "floor.npz")["z"]))
if not np.isfinite(z0):
    z0 = 0.0
origin = np.array(
    [grid["x0"] + grid["step"] * grid["nx"] / 2, grid["y0"] + grid["step"] * grid["ny"] / 2, z0]
)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.name = id0 + " 区 · 第三版 · 地形补齐"
sc.unit_settings.system = "METRIC"
sc.unit_settings.scale_length = 1.0
sc.unit_settings.length_unit = "METERS"
sc["scene_id"] = id0
sc["local_origin_m"] = origin.tolist()
sc["unit"] = "m, Z up"
sc["revision"] = "area-preview-03-closure"
sc["范围"] = "按全部有效观测范围生成，仅在范围内估算，10 为原无网格的占位地面。"
sc["核查"] = "对象级预览。体块、车种和树干是拟合结果，独立复验尚未完成。"
sc["模板"] = "Kenney Car Kit · CC0 · metric adaptations + procedural bus"
sc["input_mask_sha256"] = ev["mask"]
sc["mesh_sha256"] = ev["mesh"]
cat = ["未判表面", "建筑", "硬质地面", "树木", "草地", "裸土", "水面", "车辆"]
colors = ev["colors"]
groups = {
    "buildings": "01　建筑",
    "vehicles": "02　车辆",
    "trees": "03　树木与树群",
    "terrain": "04　原地表（含估高）",
    "levels": "05　平台与顶棚",
}
models = dict(
    tracked="履带式工程机械", sedan="轿车",
    suv="SUV",
    mpv="多用途车",
    van="面包车",
    bus="客车",
    pickup="皮卡",
    box_truck="厢式货车",
    flatbed="平板货车",
)
materials = {}
root = {}
tiles = {}
shared = {}
manifest = {}
for k, v in groups.items():
    c = bpy.data.collections.new(v)
    sc.collection.children.link(c)
    root[k] = c


for code, name in [("inferred_reliable", "06　新增地面 · 可靠推断"), ("inferred_uncertain", "07　新增地面 · 待核展示"), ("display","08　遮挡区地面 · 仅供浏览"),("closure","09　余留地面 · 拟合估算"),("nomesh","10　原无网格 · 临时占位")]:
    c=bpy.data.collections.new(name)
    sc.collection.children.link(c)
    root[code]=c
sc["新增地形"]="关闭 10 可隐藏无网格占位，关闭 09 可回到原浏览版，再关闭 08 可查看三版原交付，依次关闭 07、06 可对照装配候选与二版。07 到 10 只供查看。04 沿用地面含历史估高。"
def layer(k, t):
    if (k, t) not in tiles:
        c = bpy.data.collections.new(groups[k][:2] + "  /  " + t)
        root[k].children.link(c)
        tiles[k, t] = c
    return tiles[k, t]


def material(i):
    if i not in materials:
        m = bpy.data.materials.new("%02d · " % i + cat[i])
        m.diffuse_color = tuple(lin(k / 255.0) for k in colors[i]) + (1.0,)
        m.metallic = 0.0
        m.roughness = 1.0
        materials[i] = m
    return materials[i]


def meshnew(name, vs, fs, idx):
    m = bpy.data.meshes.new(name)
    m.from_pydata(vs.tolist(), [], fs.tolist())
    m.materials.append(material(idx))
    m.update()
    return m


for k in groups:
    records = read(s / (k + ".json"))
    ar = np.load(s / (k + ".npz"))
    verts, fs, flags = ar["v"], ar["f"], ar["part"]
    for rec in records:
        i = rec["v0"]
        j = rec["f0"]
        key = rec["id"]
        t = rec["tile"]
        idx = rec["cat"]
        v = verts[i : i + rec["nv"]].astype("f8")
        f = fs[j : j + rec["nf"]]
        part = flags[i : i + rec["nv"]]
        title = cat[idx]
        if k == "vehicles":
            typ = rec["kind"]
            title = models.get(typ, typ)
            position = np.asarray(rec["position"])
            if typ not in shared:
                m = np.load((s if typ=="tracked" else lib) / (typ + ".npz"))
                shared[typ] = meshnew("车辆模板 · " + title, m["v"], np.load(s/"template-faces.npz")[typ], idx)
            mesh = shared[typ]
            if rec.get("proxy_kind") == "narrow":
                title = "窄体车辆 · 类型待核"
            elif rec.get("proxy_kind") in ("enclosed","tractor","long_van","tracked"):
                title = {"enclosed":"封闭车体","tractor":"牵引车头","long_van":"长轴面包车","tracked":"履带式工程机械"}[rec["proxy_kind"]]+" · 近似"
            elif typ=="bus" and rec.get("shape_review")=="box":
                title = "长车 · 车型待核"
        else:
            position = np.r_[rec["xy"], v[:, 2].min()]
            if k == "trees" and rec["stem_count"] > 1:
                title = "树群"
            mesh = meshnew(key, v - position, f, idx)
        if k == "levels":
            title = {"platform":"平台","cover":"顶棚候选","elevated":"其他高面"}[rec["kind"]]
        ob = bpy.data.objects.new(key + "  " + title, mesh)
        if k=="terrain":
            origin_code=rec["source"]
            if rec.get("wall_edge"):ob["接缝"]="沿墙脚向内搭接一格，非新增观测"
            ob["地形来源"]=origin_code
            if origin_code in ("display","closure","nomesh"):
                ob["分类编号"]=int(rec["semantic_id"])
                ob["颜色依据"]="邻接地表延色 · 类别未判" if rec["view_color"] else "边界估计或未判"
            if origin_code=="baseline":layer(k,t).objects.link(ob)
            else:
                root[origin_code].objects.link(ob)
                ob["适用范围"]="仅供浏览" if rec["uncertain"] else "粗模装配"
                ob["区域编号"]=rec["patches"]
        else:
            layer(k, t).objects.link(ob)
        ob.location = (position - origin).tolist()
        ob.color = material(idx).diffuse_color
        ob["object_id"] = key
        ob["category"] = idx
        ob["tile"] = t
        ob["group"] = k
        if "in_core" in rec:
            ob["核心区"] = rec["in_core"]
        if "uncertain" in rec:
            ob["待复核"] = bool(rec["uncertain"])
        if "area" in rec:
            ob["面积_m2"] = float(rec["area"])
        if k == "vehicles":
            ob.rotation_mode = "QUATERNION"
            ob.rotation_quaternion = Matrix(rec["rotation"]).to_quaternion()
            ob.scale = rec["scale"]
            ob["template"] = typ
            ob["车型候选"] = title
            ob["尺寸_m"] = rec["size"]
            ob["多视角数量"] = rec["count"]
            ob["静态待核"] = rec["time_uncertain"]
            ob["观测时段"] = rec["epochs"]
            ob["接地调整_m"] = float(rec["adjustment"])
            ob["重新估算路面"] = bool(rec["level_refit"])
            ob["外形复核视角数"] = int(rec["shape_views"])
            ob["外形同意视角"] = int(rec["shape_agree"])
            if rec.get("proxy_kind")=="tracked":ob["外形依据"] = "履带及上部体量示意，机械臂姿态未知"
            if rec["floor_gap"] is not None:ob["最大轮底差_m"] = float(rec["floor_gap"])
            ob["观测图号"] = ",".join(map(str,rec["support_ids"]))
            ob["车型待核"] = rec["uncertain"]
            ob["车头待核"] = rec["direction_uncertain"]
            ob["接地待核"] = rec["touch_uncertain"]
            ob["地表接触点"] = rec["contact_count"]
            ob["train_views"] = ",".join(map(str, rec["views"]))
        if k == "levels":
            ob["建模依据"] = "多视角表面观测，底部敞开"
            ob["拟合类型"] = title
            ob["离地高度_m"] = rec["height"]
        if k == "buildings":
            ob["底部收回_m2"] = float(rec["cut"])
            ob["上部保留_m2"] = float(rec["overhang"])
            ob["主体高度_m"] = rec["high"]
            ob["附属高面"] = rec["caps"]
            ob["孔洞"] = rec["holes"]
        if k == "trees":
            for z, label in enumerate(("树冠", "根颈", "主干", "主枝")):
                ids = np.flatnonzero(part == z).tolist()
                if ids:
                    ob.vertex_groups.new(name=label).add(ids, 1.0, "REPLACE")
            ob["stem_count"] = rec["stem_count"]
            ob["推断树干"] = True
            ob["推断短枝数"] = len(rec.get("support_links",[]))
            ob["待核分离树冠"] = int(rec.get("pending_lobes",0))
            ob["未落在地表的根部"] = int(rec["stem_count"]-rec["grounded"])
            ob["冠形依据"] = "分层点云与视线约束" if rec.get("shape")=="occupied_train" else "多方向轮廓拟合"
            ob["树木分区面积_m2"] = float(rec["area"])
            del ob["面积_m2"]
            ob["落在地表的根颈"] = rec["grounded"]
            ob["离地高度分位_m"] = [rec["low"], rec["high"]]
            ob["体素占用代理"] = rec["proxy"]
            ob["四层占用体素数"] = rec["profile"]
            ob["树冠点数"] = rec["points"]
            ob["体素边长_m"] = rec["voxel"]
        manifest[key] = [ob.name, rec["nf"], idx, t]
    print("group", k, "objects", len(records), flush=True)
bpy.context.view_layer.update()
e = Vector(view["eye"]).normalized()
rotation = (-e).to_track_quat("-Z", "Y")
basis = np.asarray(view["b"])
shift = (np.asarray(view["centre"]) - basis[:2] @ origin) @ basis[:2]
distance = max(view["extent"][0], 1.79 * view["extent"][1]) * 0.84
for screen in bpy.data.screens:
    for a in screen.areas:
        if a.type != "VIEW_3D":
            continue
        sp = a.spaces.active
        sp.clip_start = 0.06
        sp.clip_end = max(3000.0, 4 * distance)
        sp.shading.type = "SOLID"
        sp.shading.light = "STUDIO"
        sp.shading.color_type = "MATERIAL"
        sp.shading.show_shadows = False
        sp.shading.show_cavity = False
        sp.shading.show_specular_highlight = False
        sp.shading.show_object_outline = False
        sp.shading.background_type = "VIEWPORT"
        sp.shading.background_color = (0.8, 0.84, 0.86)
        sp.overlay.show_overlays = False
        sp.show_gizmo = True
        rv = sp.region_3d
        rv.view_perspective = "ORTHO"
        rv.view_distance = distance
        rv.view_location = Vector(shift)
        rv.view_rotation = rotation
sc.view_settings.view_transform = "Standard"
sc.world = bpy.data.worlds.new("中性背景")
sc.world.color = (0.8, 0.84, 0.86)
bpy.context.preferences.filepaths.save_version = 0
dest = out / "scene.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True)
(s / "pack.json").write_text(
    json.dumps(
        dict(
            index=manifest,
            geometry=origin.tolist(),
            sha=digest(dest),
            size=dest.stat().st_size,
            blender=bpy.app.version_string,
        ),
        ensure_ascii=False,
    )
)
print(
    "Saved",
    len(sc.objects),
    "objects",
    len(shared),
    "templates",
    len(materials),
    "materials",
    dest.stat().st_size,
    "bytes",
    bpy.app.version_string,
)
