import json
import math
import os
import random
import sys

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
BJ, GN = argv[0], argv[1]
PREFIX = argv[2] if len(argv) > 2 else ""
VIEWS = (argv[3] if len(argv) > 3 else "sw,top").split(",")
HALF = float(os.environ.get("HYB_HALF", "145"))

# ---------------- 清掉旧的 buildings / 旧地面前景
for nm in ("buildings", "ground_fill"):
    o = bpy.data.objects.get(nm)
    if o:
        bpy.data.objects.remove(o, do_unlink=True)

# ---------------- 地面填充（补 Terra 空洞）
g = np.load(GN)
cls, zmap, x0, y0, cell, nx, ny = (g["cls"], g["z"], float(g["x0"]), float(g["y0"]),
                                   float(g["cell"]), int(g["nx"]), int(g["ny"]))
z_flat = float(np.nanpercentile(zmap, 50))


def mat(name, color, rough=0.9):
    m = bpy.data.materials.get(name)
    if m:
        bpy.data.materials.remove(m, do_unlink=True)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 60.0 if name != "grass_fill" else 120.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    c0 = tuple(max(0.0, x * 0.72) for x in color)
    c1 = tuple(min(1.0, x * 1.22) for x in color)
    ramp.color_ramp.elements[0].color = (*c0, 1)
    ramp.color_ramp.elements[1].color = (*c1, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    return m


CLS = {
    4: ("asphalt", (0.13, 0.13, 0.14), -0.02),
    6: ("pavement", (0.58, 0.56, 0.52), 0.04),
    8: ("grass_fill", (0.25, 0.38, 0.17), 0.08),
    9: ("grass_fill", (0.25, 0.38, 0.17), 0.08),
    10: ("farmland", (0.38, 0.36, 0.22), 0.07),
    11: ("bare_soil", (0.46, 0.39, 0.30), 0.06),
    12: ("water", (0.07, 0.20, 0.28), -0.15),
    20: ("sports", (0.18, 0.32, 0.42), 0.05),
    7: ("grass_fill", (0.25, 0.38, 0.17), 0.08),
}
# 只补 Terra 没覆盖到的格子，避免与摄影测量面 z-fighting
cov = np.zeros((nx, ny), bool)
for o in bpy.data.objects:
    if o.type != "MESH" or not o.name.startswith("Block"):
        continue
    me_ = o.data
    n = len(me_.polygons)
    if n == 0:
        continue
    c = np.empty(n * 3, np.float32)
    me_.polygons.foreach_get("center", c)
    c = c.reshape(n, 3)
    ii = np.clip(((c[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    jj = np.clip(((c[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    cov[ii, jj] = True
print("terra coverage cells", int(cov.sum()), "of", cov.size, flush=True)

gv, gf, gm = [], [], []
mat_index = {}
for _k, (nm, col, off) in CLS.items():
    if nm not in mat_index:
        mat_index[nm] = len(mat_index)
mats = [None] * len(mat_index)
for k, (nm, col, off) in CLS.items():
    mats[mat_index[nm]] = mat(nm, col)
for k, (nm, col, off) in CLS.items():
    xs, ys = np.where((cls == k) & (~cov))
    for xx, yy in zip(xs, ys):
        X, Y = x0 + xx * cell, y0 + yy * cell
        b = len(gv)
        z = z_flat + off
        gv.extend([(X, Y, z), (X + cell, Y, z), (X + cell, Y + cell, z), (X, Y + cell, z)])
        gf.append((b, b + 1, b + 2, b + 3))
        gm.append(mat_index[nm])
me_g = bpy.data.meshes.new("ground_fill")
me_g.from_pydata(gv, [], gf)
me_g.validate()
for m in mats:
    me_g.materials.append(m)
for p_, mi in zip(me_g.polygons, gm):
    p_.material_index = mi
obg = bpy.data.objects.new("ground_fill", me_g)
bpy.context.collection.objects.link(obg)
print("ground_fill faces", len(me_g.polygons), flush=True)

# ---------------- 窗户图集（程序化，带窗框/反光/窗帘）
def make_window_atlas(path, cell=256):
    import numpy as np
    rng = np.random.default_rng(7)
    H = W = cell * 2
    img = np.zeros((H, W, 4), np.float32)
    for ci in range(4):
        cx, cy = (ci % 2) * cell, (ci // 2) * cell
        glass = rng.uniform(0.18, 0.30)
        grad = np.repeat(np.linspace(1.35, 0.75, cell)[:, None], cell, axis=1)
        rgb = np.stack([grad * glass * 1.05, grad * glass * 1.15, grad * glass * 1.35], -1)
        # 天空反光斜条
        yy, xx = np.mgrid[0:cell, 0:cell]
        band = np.exp(-((yy - 0.35 * cell - 0.25 * xx) ** 2) / (2 * (0.10 * cell) ** 2))
        rgb += band[..., None] * np.array([0.55, 0.68, 0.80])
        # 窗帘（下沿或侧沿）
        if ci in (1, 3):
            top = int(cell * rng.uniform(0.55, 0.75))
            rgb[:top, :, :] = np.array([0.62, 0.58, 0.52]) * rng.uniform(0.85, 1.05)
        # 窗框
        f = max(10, int(cell * 0.11))
        rgb[:f, :, :] = 0.90; rgb[-f:, :, :] = 0.90
        rgb[:, :f, :] = 0.90; rgb[:, -f:, :] = 0.90
        rgb[f:f + 6, :, :] *= 0.35   # 上沿阴影
        rgb[:, f:f + 6, :] *= 0.55
        mid = cell // 2
        rgb[mid - 3:mid + 3, :, :] = 0.88
        img[cy:cy + cell, cx:cx + cell, :3] = np.clip(rgb, 0, 1)
        img[cy:cy + cell, cx:cx + cell, 3] = 1.0
    im = bpy.data.images.new("window_atlas", W, H, alpha=True)
    im.pixels = img.reshape(-1).tolist()
    im.filepath_raw = path
    im.file_format = "PNG"
    im.save()
    return im


ATLAS = make_window_atlas("/tmp/window_atlas.png")

# ---------------- 建筑
M = {
    "wall": "wall_plaster", "wall2": "wall_warm", "plinth": "plinth_stone",
    "glass": "glass_window", "balcony": "balcony_slab", "balsolid": "balcony_parapet",
    "roof": "roof_membrane", "roofbox": "roof_equipment", "pv": "roof_pv", "tank": "roof_tank",
}
order = list(M.keys())
M["glasstex"] = "glass_textured"
order = list(M.keys())
bmats = []
for k in order:
    if M[k] in ("roof_membrane", "roof_pv", "roof_tank"):
        m = bpy.data.materials.new(M[k] + "_proc")
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 28.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        if M[k] == "roof_membrane":
            ramp.color_ramp.elements[0].color = (0.42, 0.42, 0.43, 1)
            ramp.color_ramp.elements[1].color = (0.62, 0.62, 0.60, 1)
        elif M[k] == "roof_pv":
            ramp.color_ramp.elements[0].color = (0.05, 0.07, 0.12, 1)
            ramp.color_ramp.elements[1].color = (0.12, 0.16, 0.26, 1)
        else:
            ramp.color_ramp.elements[0].color = (0.62, 0.63, 0.64, 1)
            ramp.color_ramp.elements[1].color = (0.78, 0.78, 0.76, 1)
        nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.55 if M[k] == "roof_pv" else 0.85
        bmats.append(m)
        continue
    if M[k] == "glass_textured":
        m = bpy.data.materials.new("glass_textured")
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = ATLAS
        tex.interpolation = "Linear"
        uv = nt.nodes.new("ShaderNodeUVMap")
        nt.links.new(uv.outputs[0], tex.inputs[0])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.18
        bsdf.inputs["Metallic"].default_value = 0.35
        bmats.append(m)
        continue
    m = bpy.data.materials.get(M[k])
    if m is None:
        m = bpy.data.materials.new(M[k])
        m.use_nodes = True
    bmats.append(m)
midx = {k: i for i, k in enumerate(order)}

B = json.load(open(BJ))["buildings"]
v, f, fm = [], [], []


def quad(p0, p1, p2, p3, key):
    b = len(v)
    v.extend([p0, p1, p2, p3])
    f.append((b, b + 1, b + 2, b + 3))
    fm.append(midx[key])


def box(cx, cy, cz, sx, sy, sz, key, rot=0.0):
    c, s = math.cos(rot), math.sin(rot)
    pts = []
    for dx, dy, dz in ((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0),
                       (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)):
        x, y = dx * sx / 2, dy * sy / 2
        pts.append((cx + x * c - y * s, cy + x * s + y * c, cz + dz * sz))
    b = len(v)
    v.extend(pts)
    for q in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
        f.append(tuple(b + i for i in q))
        fm.append(midx[key])


FLOOR = 2.9
for bi, bd in enumerate(B):
    poly = np.array(bd["poly"], float)
    if len(poly) < 3:
        continue
    base, H = bd["base_z"], max(bd["height"], 2.5)
    nF = max(1, int(round(H / FLOOR)))
    fh = H / nF
    tall = H >= 20
    ctr = poly.mean(0)
    topz = base + H
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        b = len(v)
        v.extend([(ctr[0], ctr[1], topz), (p[0], p[1], topz), (q[0], q[1], topz)])
        f.append((b, b + 1, b + 2))
        fm.append(midx["roof"])
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        d = q - p
        L = float(np.linalg.norm(d))
        if L < 0.5:
            continue
        u = d / L
        nout = np.array([u[1], -u[0]])
        if np.dot(nout, (p + q) / 2 - ctr) < 0:
            nout = -nout
        for k in range(nF):
            z0, z1 = base + k * fh, base + (k + 1) * fh
            quad((p[0], p[1], z0), (q[0], q[1], z0), (q[0], q[1], z1), (p[0], p[1], z1),
                 "wall" if bi % 3 else "wall2")
        nb = max(1, int(L // 3.1))
        bay = L / nb
        for k in range(nF):
            z0 = base + k * fh
            wz0, wz1 = z0 + fh * 0.34, z0 + fh * 0.86
            for j in range(nb):
                a = p + u * ((j + 0.16) * bay) + nout * 0.05
                c = p + u * ((j + 0.84) * bay) + nout * 0.05
                quad((a[0], a[1], wz0), (c[0], c[1], wz0), (c[0], c[1], wz1), (a[0], a[1], wz1), "glasstex")
        if tall and L > 8:
            for k in range(1, nF):
                z0 = base + k * fh
                for j in range(nb):
                    a = p + u * ((j + 0.2) * bay) + nout * 0.02
                    c = p + u * ((j + 0.8) * bay) + nout * 0.02
                    box((a[0] + c[0]) / 2 + nout[0] * 0.45, (a[1] + c[1]) / 2 + nout[1] * 0.45,
                        z0 - 0.09, 0.6 * bay, 1.55, 0.18, "balcony", math.atan2(u[1], u[0]))
                    box((a[0] + c[0]) / 2 + nout[0] * 1.12, (a[1] + c[1]) / 2 + nout[1] * 1.12,
                        z0 + 0.52, 0.6 * bay, 0.10, 1.05, "balsolid", math.atan2(u[1], u[0]))
        box((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, topz, L, 0.35, 1.25, "roof", math.atan2(u[1], u[0]))
        box((p[0] + q[0]) / 2 + nout[0] * 0.1, (p[1] + q[1]) / 2 + nout[1] * 0.1,
            base, L, 0.24, 1.15, "plinth", math.atan2(u[1], u[0]))
    if bd["area_m2"] > 150:
        r = random.Random(bd["id"])
        n_units = 3 if bd["area_m2"] > 800 else 1
        for _ in range(n_units):
            box(ctr[0] + r.uniform(-6, 6), ctr[1] + r.uniform(-6, 6), topz,
                r.uniform(2.5, 5), r.uniform(2.5, 4), r.uniform(2.0, 3.6), "roofbox", r.uniform(0, 3.14))
        # 屋面光伏阵列（成排）
        if bd["area_m2"] > 500 and H < 40:
            for row in range(3):
                for col in range(4):
                    px = ctr[0] + (col - 1.5) * 3.2 + r.uniform(-0.3, 0.3)
                    py = ctr[1] + (row - 1) * 2.6 + r.uniform(-0.3, 0.3)
                    box(px, py, topz + 0.05, 2.6, 1.1, 0.10, "pv", 0.0)
        # 水箱
        if bd["area_m2"] > 600:
            box(ctr[0] + r.uniform(-5, 5), ctr[1] + r.uniform(-5, 5), topz,
                2.2, 2.2, 2.4, "tank", 0.0)

me = bpy.data.meshes.new("buildings")
me.from_pydata(v, [], f)
me.validate()
for m in bmats:
    me.materials.append(m)
for p_, mi in zip(me.polygons, fm):
    p_.material_index = mi
uv = me.uv_layers.new(name="UVMap")
gi = order.index("glasstex")
cellidx = 0
for poly_ in me.polygons:
    if poly_.material_index == gi:
        ci = cellidx % 4
        cellidx += 1
        u0 = 0.5 * (ci % 2); v0 = 0.5 * (ci // 2)
        uvs = [(u0, v0), (u0 + 0.5, v0), (u0 + 0.5, v0 + 0.5), (u0, v0 + 0.5)]
        for k, li in enumerate(poly_.loop_indices):
            uv.data[li].uv = uvs[k]
ob = bpy.data.objects.new("buildings", me)
bpy.context.collection.objects.link(ob)
print("buildings faces", len(me.polygons), flush=True)

sc = bpy.context.scene
cx, cy, z0, half = 252.5, -11.5, -112.0, HALF
pos = {
    "sw": ((cx + 0.9 * half, cy - 1.25 * half, z0 + 0.95 * half), (cx, cy, z0 + 5)),
    "ne": ((cx - 0.95 * half, cy + 1.25 * half, z0 + 0.95 * half), (cx, cy, z0 + 5)),
    "top": ((cx + 0.001, cy, z0 + 2.4 * half), (cx, cy, z0)),
    "detail": ((cx + 0.85 * 0.62 * half, cy - 1.15 * 0.62 * half, z0 + 0.42 * half), (cx, cy, z0 + 15)),
}
for k, (pp, tt) in pos.items():
    cam = bpy.data.objects.get("cam_" + k)
    if cam:
        cam.location = Vector(pp)
        cam.rotation_euler = (Vector(tt) - Vector(pp)).to_track_quat("-Z", "Y").to_euler()
bpy.ops.wm.save_mainfile()
print("saved", flush=True)
if PREFIX:
    for vw in VIEWS:
        cam = bpy.data.objects.get("cam_" + vw)
        if not cam:
            continue
        sc.camera = cam
        sc.render.filepath = f"{PREFIX}_{vw}.png"
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath, flush=True)
print("FILL_OK")
