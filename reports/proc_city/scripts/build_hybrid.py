#!/usr/bin/env python3
"""Hybrid scene: textured Terra mesh (ground/trees/cars) + procedural buildings.

Usage:
  blender -b --python build_hybrid.py -- <terra_dir> <buildings.json> <ground.npz> <out.blend> [render_prefix]
"""
import glob
import json
import math
import os
import random
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
TERRA, BJ, GN, OUT = argv[0], argv[1], argv[2], argv[3]
RENDER_PREFIX = argv[4] if len(argv) > 4 else ""

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.unit_settings.scale_length = 1.0

# ---------------------------------------------------------------- import Terra
objs = []
for f in sorted(glob.glob(os.path.join(TERRA, "Block_*", "*.obj"))):
    before = set(bpy.data.objects)
    try:
        bpy.ops.wm.obj_import(filepath=f, use_split_objects=False, use_split_groups=False,
                              import_vertex_groups=False, forward_axis="Y", up_axis="Z")
    except Exception as exc:
        print("import failed", f, exc, flush=True)
        continue
    new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    objs.extend(new)
    print("imported", os.path.basename(f), len(new), [len(o.data.polygons) for o in new], flush=True)
print("total imported objects", len(objs), flush=True)

# ---------------------------------------------------------------- building mask
B = json.load(open(BJ))["buildings"]
g = np.load(GN)
gz, x0, y0, cell, nx, ny = g["z"], float(g["x0"]), float(g["y0"]), float(g["cell"]), int(g["nx"]), int(g["ny"])

mask = np.zeros((nx, ny), bool)
for b in B:
    p = np.array(b["poly"], float)
    xmin, ymin = p.min(0)
    xmax, ymax = p.max(0)
    i0 = max(0, int((xmin - x0) / cell)); i1 = min(nx - 1, int((xmax - x0) / cell) + 1)
    j0 = max(0, int((ymin - y0) / cell)); j1 = min(ny - 1, int((ymax - y0) / cell) + 1)
    if i1 <= i0 or j1 <= j0:
        continue
    ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
    px = x0 + (ii + 0.5) * cell
    py = y0 + (jj + 0.5) * cell
    inside = np.zeros(ii.shape, bool)
    n = len(p)
    for k in range(n):
        x1_, y1_ = p[k]; x2_, y2_ = p[(k + 1) % n]
        cond = ((y1_ > py) != (y2_ > py))
        xint = (x2_ - x1_) * (py - y1_) / np.where(y2_ - y1_ == 0, 1e-9, y2_ - y1_) + x1_
        inside ^= cond & (px < xint)
    mask[ii[inside], jj[inside]] = True
print("mask cells", int(mask.sum()), flush=True)

# ---------------------------------------------------------------- delete photo buildings
deleted = 0
for ob in objs:
    me = ob.data
    n = len(me.polygons)
    if n == 0:
        continue
    cen = np.empty(n * 3, np.float32)
    me.polygons.foreach_get("center", cen)
    cen = cen.reshape(n, 3)
    ii = np.clip(((cen[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    jj = np.clip(((cen[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    zsurf = gz[ii, jj]
    kill = mask[ii, jj] & (cen[:, 2] > np.nan_to_num(zsurf, nan=-999) + 1.2)
    idx = np.flatnonzero(kill)
    if len(idx) == 0:
        continue
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    doomed = [bm.faces[i] for i in idx]
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    bm.to_mesh(me)
    bm.free()
    deleted += len(idx)
    print("deleted", len(idx), "faces from", ob.name, "left", len(me.polygons), flush=True)
print("deleted total", deleted, flush=True)

# ---------------------------------------------------------------- procedural buildings
M = {}


def mat(name, color, rough=0.7, metal=0.0, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        m.blend_method = "BLEND"
    m.diffuse_color = (*color, alpha)
    return m


M["wall"] = mat("wall_plaster", (0.90, 0.89, 0.86), 0.72)
M["wall2"] = mat("wall_warm", (0.84, 0.78, 0.68), 0.75)
M["plinth"] = mat("plinth_stone", (0.45, 0.45, 0.47), 0.8)
M["glass"] = mat("glass_window", (0.10, 0.16, 0.24), 0.12, 0.25)
M["balcony"] = mat("balcony_slab", (0.93, 0.92, 0.89), 0.65)
M["balsolid"] = mat("balcony_parapet", (0.88, 0.87, 0.84), 0.7)
M["roof"] = mat("roof_membrane", (0.55, 0.55, 0.56), 0.9)
M["roofbox"] = mat("roof_equipment", (0.72, 0.72, 0.70), 0.8)

order = list(M.keys())
midx = {k: i for i, k in enumerate(order)}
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
    base = bd["base_z"]
    H = max(bd["height"], 2.5)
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
            wz0 = z0 + fh * 0.34
            wz1 = z0 + fh * 0.86
            for j in range(nb):
                a = p + u * ((j + 0.16) * bay) + nout * 0.05
                c = p + u * ((j + 0.84) * bay) + nout * 0.05
                quad((a[0], a[1], wz0), (c[0], c[1], wz0), (c[0], c[1], wz1), (a[0], a[1], wz1), "glass")
        if tall and L > 8:
            for k in range(1, nF):
                z0 = base + k * fh
                for j in range(nb):
                    a = p + u * ((j + 0.2) * bay) + nout * 0.02
                    c = p + u * ((j + 0.8) * bay) + nout * 0.02
                    box((a[0] + c[0]) / 2 + nout[0] * 0.45, (a[1] + c[1]) / 2 + nout[1] * 0.45,
                        z0 - 0.09, (0.6 * bay), 1.55, 0.18, "balcony", math.atan2(u[1], u[0]))
                    box((a[0] + c[0]) / 2 + nout[0] * 1.12, (a[1] + c[1]) / 2 + nout[1] * 1.12,
                        z0 + 0.52, (0.6 * bay), 0.10, 1.05, "balsolid", math.atan2(u[1], u[0]))
        box((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, topz, L, 0.25, 1.0, "roof", math.atan2(u[1], u[0]))
        box((p[0] + q[0]) / 2 + nout[0] * 0.1, (p[1] + q[1]) / 2 + nout[1] * 0.1,
            base, L, 0.24, 1.15, "plinth", math.atan2(u[1], u[0]))
    if bd["area_m2"] > 150:
        r = random.Random(bd["id"])
        for _ in range(2 if H > 20 else 1):
            box(ctr[0] + r.uniform(-4, 4), ctr[1] + r.uniform(-4, 4), topz,
                r.uniform(2.5, 5), r.uniform(2.5, 4), r.uniform(2.0, 3.6), "roofbox", r.uniform(0, 3.14))

me = bpy.data.meshes.new("buildings")
me.from_pydata(v, [], f)
me.validate()
for k in order:
    me.materials.append(M[k])
for poly_, mi in zip(me.polygons, fm):
    poly_.material_index = mi
ob = bpy.data.objects.new("buildings", me)
bpy.context.collection.objects.link(ob)
print("buildings faces", len(me.polygons), flush=True)

# ---------------------------------------------------------------- light / camera / render
world = bpy.data.worlds.new("sky")
sc.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (0.62, 0.74, 0.88, 1.0)
bg.inputs[1].default_value = 0.75

sun_d = bpy.data.lights.new("sun", type="SUN")
sun_d.energy = 3.4
sun_d.angle = math.radians(2.0)
sun = bpy.data.objects.new("sun", sun_d)
bpy.context.collection.objects.link(sun)
sun.rotation_euler = (math.radians(42), 0, math.radians(125))

sc.render.engine = "CYCLES"
sc.cycles.samples = int(os.environ.get("HYB_SAMPLES", "40"))
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 5
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    sc.cycles.device = "GPU"
except Exception as exc:
    print("gpu setup skipped", exc)
sc.render.resolution_x = 1800
sc.render.resolution_y = 1100
sc.view_settings.view_transform = "AgX"


def add_cam(name, pos, tgt, lens=35):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    o = bpy.data.objects.new(name, cd)
    bpy.context.collection.objects.link(o)
    o.location = Vector(pos)
    o.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    return o


cx, cy = 252.5, -11.5
half = 235.0
z0 = -112.0
cams = {
    "sw": add_cam("cam_sw", (cx + 0.9 * half, cy - 1.25 * half, z0 + 0.95 * half), (cx, cy, z0 + 8)),
    "ne": add_cam("cam_ne", (cx - 0.95 * half, cy + 1.25 * half, z0 + 0.95 * half), (cx, cy, z0 + 8)),
    "top": add_cam("cam_top", (cx + 0.001, cy, z0 + 2.2 * half), (cx, cy, z0), lens=40),
    "detail": add_cam("cam_detail", (cx + 0.85 * 150, cy - 1.15 * 150, z0 + 95), (cx, cy, z0 + 28), lens=45),
}

bpy.ops.wm.save_as_mainfile(filepath=OUT)
print("saved", OUT, flush=True)
VIEWS = os.environ.get("HYB_VIEWS", "sw,ne,top,detail").split(",")
if RENDER_PREFIX:
    for name, cam in cams.items():
        if name not in VIEWS:
            continue
        sc.camera = cam
        sc.render.filepath = f"{RENDER_PREFIX}_{name}.png"
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath, flush=True)
print("HYBRID_OK")
