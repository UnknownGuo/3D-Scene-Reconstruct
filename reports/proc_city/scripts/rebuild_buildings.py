import json
import math
import os
import random
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
BJ = argv[0]
PREFIX = argv[1] if len(argv) > 1 else ""
VIEWS = (argv[2] if len(argv) > 2 else "sw,detail").split(",")

old = bpy.data.objects.get("buildings")
if old:
    bpy.data.objects.remove(old, do_unlink=True)

M = {
    "wall": "wall_plaster", "wall2": "wall_warm", "plinth": "plinth_stone",
    "glass": "glass_window", "balcony": "balcony_slab", "balsolid": "balcony_parapet",
    "roof": "roof_membrane", "roofbox": "roof_equipment",
}
order = list(M.keys())
mats = []
for k in order:
    m = bpy.data.materials.get(M[k])
    if m is None:
        m = bpy.data.materials.new(M[k])
        m.use_nodes = True
    mats.append(m)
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
            wz0, wz1 = z0 + fh * 0.34, z0 + fh * 0.86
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
                        z0 - 0.09, 0.6 * bay, 1.55, 0.18, "balcony", math.atan2(u[1], u[0]))
                    box((a[0] + c[0]) / 2 + nout[0] * 1.12, (a[1] + c[1]) / 2 + nout[1] * 1.12,
                        z0 + 0.52, 0.6 * bay, 0.10, 1.05, "balsolid", math.atan2(u[1], u[0]))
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
for m in mats:
    me.materials.append(m)
for p_, mi in zip(me.polygons, fm):
    p_.material_index = mi
ob = bpy.data.objects.new("buildings", me)
bpy.context.collection.objects.link(ob)
print("new buildings faces", len(me.polygons), "objects", len(B), flush=True)

sc = bpy.context.scene
from mathutils import Vector
cx, cy, z0, half = 252.5, -11.5, -112.0, 145.0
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
if PREFIX:
    for vw in VIEWS:
        cam = bpy.data.objects.get("cam_" + vw)
        if not cam:
            continue
        sc.camera = cam
        sc.render.filepath = f"{PREFIX}_{vw}.png"
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath, flush=True)
print("REBUILD_OK")
