#!/usr/bin/env python3
"""Build a clean procedural city for the A region in Blender.

Usage:
  blender -b --python build_city.py -- <buildings.json> <ground.npz> <vegetation.json> <out.blend> [render_prefix]
"""
import json
import math
import random
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
BJ, GN, VG, OUT = argv[0], argv[1], argv[2], argv[3]
RENDER_PREFIX = argv[4] if len(argv) > 4 else ""

# ---------------------------------------------------------------- scene reset
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene

# ---------------------------------------------------------------- materials
def mat(name, color, rough=0.6, metal=0.0, alpha=1.0, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        m.blend_method = "BLEND"
    if emit > 0:
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit
    m.diffuse_color = (*color, alpha)
    return m


M = {
    "wall": mat("wall_plaster", (0.90, 0.89, 0.86), 0.72),
    "wall2": mat("wall_warm", (0.82, 0.76, 0.66), 0.75),
    "plinth": mat("plinth_stone", (0.42, 0.42, 0.44), 0.8),
    "glass": mat("glass_window", (0.10, 0.16, 0.24), 0.12, 0.25, 1.0),
    "glassrail": mat("glass_railing", (0.55, 0.72, 0.80), 0.08, 0.0, 0.35),
    "balcony": mat("balcony_slab", (0.93, 0.92, 0.89), 0.65),
    "balcony_solid": mat("balcony_parapet", (0.88, 0.87, 0.84), 0.7),
    "metal": mat("metal_rail", (0.35, 0.36, 0.38), 0.35, 0.9),
    "roof": mat("roof_membrane", (0.55, 0.55, 0.56), 0.9),
    "roofbox": mat("roof_equipment", (0.72, 0.72, 0.70), 0.8),
    "road": mat("asphalt", (0.16, 0.16, 0.17), 0.95),
    "pave": mat("pavement", (0.62, 0.60, 0.56), 0.9),
    "grass": mat("grass", (0.27, 0.42, 0.19), 0.95),
    "grass_dark": mat("grass_dark", (0.24, 0.33, 0.18), 0.95),
    "soil": mat("bare_soil", (0.52, 0.44, 0.34), 0.95),
    "farm": mat("farmland", (0.42, 0.40, 0.24), 0.95),
    "water": mat("water", (0.08, 0.22, 0.30), 0.05, 0.3),
    "sport": mat("sports_court", (0.20, 0.35, 0.45), 0.85),
    "tree": mat("tree_canopy", (0.18, 0.38, 0.16), 0.9),
    "tree2": mat("tree_canopy2", (0.24, 0.46, 0.18), 0.9),
    "trunk": mat("tree_trunk", (0.28, 0.21, 0.14), 0.95),
    "car1": mat("car_paint_1", (0.75, 0.76, 0.78), 0.25, 0.8),
    "car2": mat("car_paint_2", (0.12, 0.14, 0.18), 0.3, 0.7),
    "car3": mat("car_paint_3", (0.55, 0.10, 0.10), 0.3, 0.7),
    "car4": mat("car_paint_4", (0.15, 0.25, 0.45), 0.3, 0.7),
    "car5": mat("car_paint_5", (0.85, 0.85, 0.82), 0.35, 0.6),
}
ORDER = list(M.keys())
MIDX = {k: i for i, k in enumerate(ORDER)}


def new_obj(name, verts, faces, mats, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.validate()
    for k in ORDER:
        me.materials.append(M[k])
    for poly, mi in zip(me.polygons, mats):
        poly.material_index = mi
        poly.use_smooth = smooth
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


# ---------------------------------------------------------------- ground
g = np.load(GN)
cls, zmap, x0, y0, cell, nx, ny = g["cls"], g["z"], float(g["x0"]), float(g["y0"]), float(g["cell"]), int(g["nx"]), int(g["ny"])
CLS2MAT = {4: ("road", -0.02), 6: ("pave", 0.05), 8: ("grass", 0.09), 9: ("grass", 0.09),
           10: ("farm", 0.07), 11: ("soil", 0.06), 12: ("water", -0.18), 20: ("sport", 0.05),
           7: ("grass", 0.09),
           0: ("grass_dark", 0.03),   # unknown → 深草地，不留洞
           1: ("pave", 0.03), 2: ("pave", 0.03), 3: ("pave", 0.03), 5: ("pave", 0.03),
           13: ("pave", 0.03), 14: ("grass_dark", 0.03), 15: ("grass_dark", 0.03),
           16: ("pave", 0.03), 17: ("grass_dark", 0.03), 18: ("pave", 0.03), 19: ("pave", 0.03)}
gv, gf, gm = [], [], []
# 大地基底：覆盖整个视野，避免任何"空洞"背景
zb = float(np.nanpercentile(zmap, 50)) - 0.35
B0 = len(gv)
gv += [(x0 - 700, y0 - 700, zb), (x0 + nx * cell + 700, y0 - 700, zb),
       (x0 + nx * cell + 700, y0 + ny * cell + 700, zb), (x0 - 700, y0 + ny * cell + 700, zb)]
gf.append((B0, B0 + 1, B0 + 2, B0 + 3))
gm.append(MIDX["soil"])
# 类栅格众数滤波（两遍），把 1 m 噪点并成连续地块
def mode_filter(a, passes=2):
    for _ in range(passes):
        stack = np.stack([np.roll(np.roll(a, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        out = np.empty_like(a)
        flat = stack.reshape(9, -1)
        for i in range(flat.shape[1]):
            out.flat[i] = np.bincount(flat[:, i].astype(np.int64), minlength=32).argmax()
        a = out
    return a


cls = mode_filter(cls.astype(np.int16), 2)
z_flat = float(np.nanpercentile(zmap, 50))
print("flat ground z", z_flat, flush=True)
for ci, (name, off) in [(c, v) for c, v in CLS2MAT.items() if v]:
    xs, ys = np.where(cls == ci)   # np.where 返回 (row=x_idx, col=y_idx)
    for xx, yy in zip(xs, ys):
        z = z_flat + off
        if not np.isfinite(z):
            continue
        X, Y = x0 + xx * cell, y0 + yy * cell
        b = len(gv)
        gv += [(X, Y, z), (X + cell, Y, z), (X + cell, Y + cell, z), (X, Y + cell, z)]
        gf.append((b, b + 1, b + 2, b + 3))
        gm.append(MIDX[name])
ground = new_obj("ground", gv, gf, gm)

# ---------------------------------------------------------------- buildings
B = json.load(open(BJ))["buildings"]
bv, bf, bm = [], [], []


def add_quad(p0, p1, p2, p3, key):
    b = len(bv)
    bv.extend([p0, p1, p2, p3])
    bf.append((b, b + 1, b + 2, b + 3))
    bm.append(MIDX[key])


def add_box(cx, cy, cz, sx, sy, sz, key, rot=0.0, buf=None):
    c, s = math.cos(rot), math.sin(rot)
    pts = []
    for dx, dy, dz in ((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0),
                       (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)):
        x, y = dx * sx / 2, dy * sy / 2
        pts.append((cx + x * c - y * s, cy + x * s + y * c, cz + dz * sz))
    vv_, ff_, mm_ = buf if buf else (bv, bf, bm)
    b = len(vv_)
    vv_.extend(pts)
    quads = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    for q in quads:
        ff_.append(tuple(b + i for i in q))
        mm_.append(MIDX[key])


FLOOR = 2.9
rng = random.Random(7)
for bi, bd in enumerate(B):
    poly = np.array(bd["poly"], float)
    if len(poly) < 3:
        continue
    base = bd["base_z"]
    H = max(bd["height"], 2.5)
    if H < 2.5:
        continue
    nF = max(1, int(round(H / FLOOR)))
    fh = H / nF
    tall = H >= 20

    # 屋顶
    ctr = poly.mean(0)
    topz = base + H
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        b = len(bv)
        bv.extend([(ctr[0], ctr[1], topz), (p[0], p[1], topz), (q[0], q[1], topz)])
        bf.append((b, b + 1, b + 2))
        bm.append(MIDX["roof"])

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
        # 墙体
        for k in range(nF):
            z0, z1 = base + k * fh, base + (k + 1) * fh
            add_quad((p[0], p[1], z0), (q[0], q[1], z0), (q[0], q[1], z1), (p[0], p[1], z1),
                     "wall" if (bi % 3) else "wall2")
        # 窗
        nb = max(1, int(L // 3.1))
        bay = L / nb
        for k in range(nF):
            z0 = base + k * fh
            wz0 = z0 + fh * 0.34
            wz1 = z0 + fh * 0.86
            for j in range(nb):
                t0 = (j + 0.16) * bay
                t1 = (j + 0.84) * bay
                a = p + u * t0 + nout * 0.05
                c = p + u * t1 + nout * 0.05
                add_quad((a[0], a[1], wz0), (c[0], c[1], wz0), (c[0], c[1], wz1), (a[0], a[1], wz1),
                         "glass")
        # 阳台（高层，只在长边）
        if tall and L > 8 and (bi % 2 == 0 or L > 16):
            for k in range(1, nF):
                z0 = base + k * fh
                for j in range(nb):
                    t0 = (j + 0.2) * bay
                    t1 = (j + 0.8) * bay
                    a = p + u * t0 + nout * 0.02
                    c = p + u * t1 + nout * 0.02
                    add_box((a[0] + c[0]) / 2 + nout[0] * 0.45, (a[1] + c[1]) / 2 + nout[1] * 0.45,
                            z0 - 0.09, (t1 - t0), 1.55, 0.18, "balcony",
                            rot=math.atan2(u[1], u[0]))
                    add_box((a[0] + c[0]) / 2 + nout[0] * 1.12, (a[1] + c[1]) / 2 + nout[1] * 1.12,
                            z0 + 0.52, (t1 - t0), 0.10, 1.05, "balcony_solid",
                            rot=math.atan2(u[1], u[0]))
        # 女儿墙
        add_box((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, topz, L, 0.25, 1.0, "roof", rot=math.atan2(u[1], u[0]))
        # 首层基座
        add_box((p[0] + q[0]) / 2 + nout[0] * 0.1, (p[1] + q[1]) / 2 + nout[1] * 0.1,
                base, L, 0.24, 1.15, "plinth", rot=math.atan2(u[1], u[0]))

    # 屋顶设备
    if bd["area_m2"] > 150:
        r = random.Random(bd["id"])
        for _ in range(2 if H > 20 else 1):
            ox, oy = r.uniform(-4, 4), r.uniform(-4, 4)
            add_box(ctr[0] + ox, ctr[1] + oy, topz, r.uniform(2.5, 5), r.uniform(2.5, 4),
                    r.uniform(2.0, 3.6), "roofbox", rot=r.uniform(0, 3.14))

bobj = new_obj("buildings", bv, bf, bm)

# ---------------------------------------------------------------- trees / cars
V = json.load(open(VG))
tv, tf, tm = [], [], []


def add_ico(cx, cy, cz, r, key, subdiv=1):
    bm_ = bmesh.new()
    bmesh.ops.create_icosphere(bm_, subdivisions=subdiv, radius=r)
    off = len(tv)
    for v in bm_.verts:
        tv.append((v.co.x + cx, v.co.y + cy, v.co.z + cz))
    bm_.faces.ensure_lookup_table()
    for f in bm_.faces:
        tf.append(tuple(off + v.index for v in f.verts))
        tm.append(MIDX[key])
    bm_.free()


def add_cyl(cx, cy, z0, r, h, key, seg=8):
    b = len(tv)
    for i in range(seg):
        a = 2 * math.pi * i / seg
        tv.append((cx + r * math.cos(a), cy + r * math.sin(a), z0))
    for i in range(seg):
        a = 2 * math.pi * i / seg
        tv.append((cx + r * math.cos(a), cy + r * math.sin(a), z0 + h))
    for i in range(seg):
        j = (i + 1) % seg
        tf.append((b + i, b + j, b + seg + j, b + seg + i))
        tm.append(MIDX[key])
    tf.append(tuple(b + i for i in range(seg)))
    tm.append(MIDX[key])
    tf.append(tuple(b + seg + i for i in range(seg)))
    tm.append(MIDX[key])


gi = lambda x, y: z_flat
trees = sorted(V["trees"], key=lambda t: -t["r"])[:900]
def in_building(x, y):
    for b in B:
        p = np.array(b["poly"])
        if x < p[:, 0].min() or x > p[:, 0].max() or y < p[:, 1].min() or y > p[:, 1].max():
            continue
        # ray casting
        inside = False
        j = len(p) - 1
        for i in range(len(p)):
            if (p[i, 1] > y) != (p[j, 1] > y):
                xi = (p[j, 0] - p[i, 0]) * (y - p[i, 1]) / (p[j, 1] - p[i, 1]) + p[i, 0]
                if x < xi:
                    inside = not inside
            j = i
        if inside:
            return True
    return False


for t in trees:
    if in_building(t["x"], t["y"]):
        continue
    t["r"] = t["r"] * 0.85
    if not (x0 <= t["x"] <= x0 + nx * cell and y0 <= t["y"] <= y0 + ny * cell):
        continue
    z = float(gi(t["x"], t["y"]))
    if not np.isfinite(z):
        continue
    rr = t["r"]
    hh = max(5.0, t["h"])
    add_cyl(t["x"], t["y"], z - 0.2, max(0.14, rr * 0.10), hh * 0.55, "trunk", 6)
    add_ico(t["x"], t["y"], z + hh * 0.55, rr, "tree", 1)
    add_ico(t["x"] + rr * 0.30, t["y"] - rr * 0.18, z + hh * 0.72, rr * 0.68, "tree2", 1)
    add_ico(t["x"] - rr * 0.25, t["y"] + rr * 0.22, z + hh * 0.80, rr * 0.55, "tree", 1)
# 沿道路补停车辆
road_xs, road_ys = np.where(cls == 4)
print("road cells", len(road_xs), flush=True)
rng2 = random.Random(11)
if len(road_xs):
    pick = rng2.sample(range(len(road_xs)), min(260, len(road_xs)))
    for pi in pick:
        X = x0 + (road_xs[pi] + 0.5) * cell
        Y = y0 + (road_ys[pi] + 0.5) * cell
        add_box(X, Y, z_flat + 0.14, 4.4, 1.85, 0.75, f"car{1 + rng2.randrange(5)}",
                math.radians(90 * rng2.randrange(2)), buf=(tv, tf, tm))
        add_box(X, Y, z_flat + 0.78, 2.4, 1.65, 0.55, "car2",
                math.radians(90 * rng2.randrange(2)), buf=(tv, tf, tm))
for c in V["cars"]:
    rot = math.radians(c["heading"])
    add_box(c["x"], c["y"], c["z"] + 0.05, c["L"], c["W"], 0.62, f"car{1 + (hash((c['x'], c['y'])) % 4)}", rot, buf=(tv, tf, tm))
    add_box(c["x"], c["y"], c["z"] + 0.67, c["L"] * 0.55, c["W"] * 0.9, 0.5, "car2", rot, buf=(tv, tf, tm))
tobj = new_obj("vegetation", tv, tf, tm, smooth=True)

# ---------------------------------------------------------------- world / light
world = bpy.data.worlds.new("sky")
sc.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (0.55, 0.68, 0.85, 1.0)
bg.inputs[1].default_value = 0.55

sun_d = bpy.data.lights.new("sun", type="SUN")
sun_d.energy = 3.2
sun_d.angle = math.radians(3.0)
sun = bpy.data.objects.new("sun", sun_d)
bpy.context.collection.objects.link(sun)
sun.rotation_euler = (math.radians(38), 0, math.radians(122))

sc.render.engine = "CYCLES"
sc.cycles.samples = 48
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 6
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    sc.cycles.device = "GPU"
except Exception as exc:
    print("cycles gpu setup skipped", exc)
sc.render.resolution_x = 1800
sc.render.resolution_y = 1100
sc.render.film_transparent = False
sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.55
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"

# ---------------------------------------------------------------- cameras
def add_cam(name, pos, tgt, lens=35):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    ob = bpy.data.objects.new(name, cd)
    bpy.context.collection.objects.link(ob)
    ob.location = Vector(pos)
    ob.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    return ob


cx, cy = 252.5, -11.5
half = 235.0
z0 = -112.0
cams = {
    "sw": add_cam("cam_sw", (cx + 0.9 * half, cy - 1.25 * half, z0 + 0.95 * half), (cx, cy, z0 + 8)),
    "ne": add_cam("cam_ne", (cx - 0.95 * half, cy + 1.25 * half, z0 + 0.95 * half), (cx, cy, z0 + 8)),
    "top": add_cam("cam_top", (cx + 0.001, cy, z0 + 2.2 * half), (cx, cy, z0), lens=40),
    "detail": add_cam("cam_detail", (cx + 0.85 * 150, cy - 1.15 * 150, z0 + 95), (cx, cy, z0 + 28), lens=45),
}

fill_d = bpy.data.lights.new("fill", type="AREA")
fill_d.energy = 900.0
fill_d.size = 300.0
fill = bpy.data.objects.new("fill", fill_d)
bpy.context.collection.objects.link(fill)
fill.location = (cx + 260, cy - 320, z_flat + 220)
fill.rotation_euler = (Vector((cx, cy, z_flat)) - fill.location).to_track_quat("-Z", "Y").to_euler()

bpy.ops.wm.save_as_mainfile(filepath=OUT)
print("saved", OUT, flush=True)

if RENDER_PREFIX:
    for name, cam in cams.items():
        sc.camera = cam
        sc.render.filepath = f"{RENDER_PREFIX}_{name}.png"
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath, flush=True)
print("BUILD_OK")
