import json
import math
import os
import random
import sys

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
BJ, GN, ATL = argv[0], argv[1], argv[2]
PREFIX = argv[3] if len(argv) > 3 else ""
VIEWS = (argv[4] if len(argv) > 4 else "sw").split(",")
HALF = float(os.environ.get("HYB_HALF", "145"))

for nm in ("buildings", "ground_fill", "buildings_tex", "vegetation"):
    o = bpy.data.objects.get(nm)
    if o:
        bpy.data.objects.remove(o, do_unlink=True)

# ---------- 地面填充（只补 Terra 空洞）
g = np.load(GN)
cls, zmap = g["cls"], g["z"]
x0, y0, cell, nx, ny = float(g["x0"]), float(g["y0"]), float(g["cell"]), int(g["nx"]), int(g["ny"])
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
    noise.inputs["Scale"].default_value = 8.0 if name in ("roof", "plinth") else (120.0 if name == "grass_fill" else 60.0)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*tuple(max(0.0, c * 0.72) for c in color), 1)
    ramp.color_ramp.elements[1].color = (*tuple(min(1.0, c * 1.22) for c in color), 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    return m


CLS = {4: ("asphalt", (0.13, 0.13, 0.14), -0.02), 6: ("pavement", (0.58, 0.56, 0.52), -0.02),
       8: ("grass_fill", (0.25, 0.38, 0.17), -0.02), 9: ("grass_fill", (0.25, 0.38, 0.17), -0.02),
       10: ("farmland", (0.38, 0.36, 0.22), -0.02), 11: ("bare_soil", (0.46, 0.39, 0.30), -0.02),
       12: ("water_fill", (0.07, 0.20, 0.28), -0.04), 20: ("sports", (0.18, 0.32, 0.42), -0.02),
       7: ("grass_fill", (0.25, 0.38, 0.17), -0.02)}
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
print("terra coverage", int(cov.sum()), "of", cov.size, flush=True)

# 单一大平面 + 类别颜色贴图（平滑，无逐格台阶），略低于 Terra 以便只在空洞处露出
gmat = bpy.data.materials.new("ground_class")
gmat.use_nodes = True
_nt = gmat.node_tree
_bsdf = _nt.nodes["Principled BSDF"]
_tex = _nt.nodes.new("ShaderNodeTexImage")
_tex.image = bpy.data.images.load("tex/ground_class.png")
_tex.interpolation = "Cubic"
_uv = _nt.nodes.new("ShaderNodeUVMap")
_nt.links.new(_uv.outputs[0], _tex.inputs[0])
_nt.links.new(_tex.outputs["Color"], _bsdf.inputs["Base Color"])
_bsdf.inputs["Roughness"].default_value = 0.92
X0, Y0 = x0, y0
X1, Y1 = x0 + nx * cell, y0 + ny * cell
zg = z_flat - 0.35
_me = bpy.data.meshes.new("ground_fill")
_me.from_pydata([(X0, Y0, zg), (X1, Y0, zg), (X1, Y1, zg), (X0, Y1, zg)], [], [(0, 1, 2, 3)])
_me.validate()
_me.materials.append(gmat)
_uvl = _me.uv_layers.new(name="UVMap")
for i, uvc in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
    _uvl.data[i].uv = uvc
bpy.context.collection.objects.link(bpy.data.objects.new("ground_fill", _me))
_bp = bpy.data.objects.get("base_plane")
if _bp is not None:
    _bp.location.z = zg - 2.0
    print("base_plane z ->", round(zg - 2.0, 1), flush=True)
print("ground plane", nx * cell, "x", ny * cell, flush=True)

# ---------- 人行道（车道腐蚀边界）+ 路缘 + 路灯
road = (cls == 4)
dil = road.copy()
for dy in (-1, 0, 1):
    for dx in (-1, 0, 1):
        dil |= np.roll(np.roll(road, dy, axis=0), dx, axis=1)
ring = dil & (~road)
print("sidewalk cells", int(ring.sum()), flush=True)
sw_mat = mat("sidewalk", (0.62, 0.60, 0.56), 0.9)
curb_mat = mat("curb", (0.72, 0.71, 0.68), 0.85)
lamp_mat = mat("lamp", (0.25, 0.26, 0.28), 0.6)
sv, sf, sm, suv = [], [], [], []
zs = z_flat + 0.12
ys_, xs_ = np.where(ring)
lamp_pts = []
for k, (yy_, xx_) in enumerate(zip(ys_, xs_)):
    X, Y = x0 + xx_ * cell, y0 + yy_ * cell
    b = len(sv)
    sv.extend([(X, Y, zs), (X + cell, Y, zs), (X + cell, Y + cell, zs), (X, Y + cell, zs)])
    sf.append((b, b + 1, b + 2, b + 3))
    sm.append(0)
    suv.append([(0, 0), (1, 0), (1, 1), (0, 1)])
    # 路缘：靠路一侧抬高 0.14
    if road[yy_, xx_] is False and k % 7 == 0:
        b2 = len(sv)
        sv.extend([(X, Y, zs + 0.02), (X + cell, Y, zs + 0.02), (X + cell, Y + cell, zs + 0.02), (X, Y + cell, zs + 0.02)])
        sf.append((b2, b2 + 1, b2 + 2, b2 + 3))
        sm.append(1)
        suv.append([(0, 0), (1, 0), (1, 1), (0, 1)])
    if k % 173 == 0:
        lamp_pts.append((X + cell * 0.5, Y + cell * 0.5))
me_s = bpy.data.meshes.new("sidewalk")
me_s.from_pydata(sv, [], sf)
me_s.validate()
me_s.materials.append(sw_mat)
me_s.materials.append(curb_mat)
for p_, mi in zip(me_s.polygons, sm):
    p_.material_index = mi
uvl_s = me_s.uv_layers.new(name="UVMap")
for k, poly_ in enumerate(me_s.polygons):
    for j, li in enumerate(poly_.loop_indices):
        uvl_s.data[li].uv = suv[k][min(j, 3)]
bpy.context.collection.objects.link(bpy.data.objects.new("sidewalk", me_s))
print("sidewalk faces", len(me_s.polygons), "lamps", len(lamp_pts), flush=True)

# 路灯（杆 + 灯头）
lv, lf, lm = [], [], []
for (lx, ly) in lamp_pts:
    b = len(lv)
    r = 0.14
    lv.extend([(lx - r, ly - r, z_flat), (lx + r, ly - r, z_flat), (lx + r, ly + r, z_flat), (lx - r, ly + r, z_flat),
               (lx - r, ly - r, z_flat + 6.2), (lx + r, ly - r, z_flat + 6.2),
               (lx + r, ly + r, z_flat + 6.2), (lx - r, ly + r, z_flat + 6.2)])
    for q in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
        lf.append(tuple(b + i for i in q)); lm.append(0)
    b2 = len(lv)
    hx = 0.55
    lv.extend([(lx - hx, ly - 0.12, z_flat + 6.15), (lx + hx, ly - 0.12, z_flat + 6.15),
               (lx + hx, ly + 0.12, z_flat + 6.15), (lx - hx, ly + 0.12, z_flat + 6.15),
               (lx - hx, ly - 0.12, z_flat + 6.4), (lx + hx, ly - 0.12, z_flat + 6.4),
               (lx + hx, ly + 0.12, z_flat + 6.4), (lx - hx, ly + 0.12, z_flat + 6.4)])
    for q in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
        lf.append(tuple(b2 + i for i in q)); lm.append(1)
me_l = bpy.data.meshes.new("lamps")
me_l.from_pydata(lv, [], lf)
me_l.validate()
me_l.materials.append(lamp_mat)
me_l.materials.append(mat("lamphead", (0.85, 0.83, 0.76), 0.4))
for p_, mi in zip(me_l.polygons, lm):
    p_.material_index = mi
bpy.context.collection.objects.link(bpy.data.objects.new("lamps", me_l))
print("lamp faces", len(me_l.polygons), flush=True)


# ---------- 植被
VEG = argv[5] if len(argv) > 5 else ""
if VEG and os.path.exists(VEG):
    V = json.load(open(VEG))
    trees = V.get("trees", V if isinstance(V, list) else [])
    leaf = mat("leaf", (0.10, 0.22, 0.08), 0.95)
    leaf2 = mat("leaf2", (0.17, 0.30, 0.10), 0.95)
    trunk = mat("trunk", (0.20, 0.15, 0.10), 0.9)
    tv, tf, tm = [], [], []
    rng = np.random.default_rng(3)

    def octa(cx, cy, cz, r, h, mm):
        base = len(tv)
        top = (cx, cy, cz + h)
        bot = (cx, cy, cz - 0.35 * h)
        ring = [(cx + r, cy, cz), (cx, cy + r, cz), (cx - r, cy, cz), (cx, cy - r, cz)]
        tv.extend([top, bot] + ring)
        for i in range(4):
            a = ring[i]
            b = ring[(i + 1) % 4]
            tf.append((base, base + 2 + i, base + 2 + (i + 1) % 4))
            tf.append((base + 1, base + 2 + (i + 1) % 4, base + 2 + i))
        for _ in range(8):
            tm.append(mm)

    B = json.load(open(BJ))["buildings"]
    _paths = []
    for _b in B:
        _poly = np.array(_b["poly"], float)
        if len(_poly) >= 3:
            _paths.append((_poly, _b["base_z"] + _b["height"]))

    def _in_poly(px, py, poly):
        n = len(poly)
        inside = False
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            if (y1 > py) != (y2 > py):
                xin = x1 + (py - y1) * (x2 - x1) / (y2 - y1 + 1e-9)
                if px < xin:
                    inside = not inside
        return inside

    def _on_building(x, y, z):
        for _pp, _top in _paths:
            if z < _top - 0.5 and _in_poly(x, y, _pp):
                return True
        return False

    # 抖动网格播撒（7 m 间距），只落在草地类、避开建筑
    trees = []
    gmask = (cls == 8) | (cls == 9) | (cls == 10)
    rng2 = np.random.default_rng(11)
    step = max(1, int(round(7.0 / cell)))
    for gi in range(0, nx, step):
        for gj in range(0, ny, step):
            sub = gmask[gi:gi + step, gj:gj + step]
            if not sub.any():
                continue
            X = x0 + (gi + 0.5) * cell + rng2.uniform(-1.8, 1.8)
            Y = y0 + (gj + 0.5) * cell + rng2.uniform(-1.8, 1.8)
            trees.append(dict(x=float(X), y=float(Y), z=z_flat,
                              h=float(rng2.uniform(5.5, 10.5)), r=float(rng2.uniform(2.0, 3.2))))
            if len(trees) >= 780:
                break
        if len(trees) >= 780:
            break
    print("procedural trees", len(trees), flush=True)
    kept = 0
    for t in trees:
        x, y = float(t.get("x", t[0] if isinstance(t, (list, tuple)) else 0)), float(t.get("y", t[1] if isinstance(t, (list, tuple)) else 0))
        z = float(t.get("z", t.get("ground_z", z_flat)))
        if _on_building(x, y, z):
            continue
        kept += 1
        h = float(t.get("h", t.get("height", rng.uniform(5, 11))))
        r = float(t.get("r", 0.30 * h)) * 0.55
        # 树干
        b = len(tv)
        tv.extend([(x - 0.18, y - 0.18, z), (x + 0.18, y - 0.18, z), (x + 0.18, y + 0.18, z), (x - 0.18, y + 0.18, z),
                   (x - 0.14, y - 0.14, z + 0.55 * h), (x + 0.14, y - 0.14, z + 0.55 * h),
                   (x + 0.14, y + 0.14, z + 0.55 * h), (x - 0.14, y + 0.14, z + 0.55 * h)])
        for q in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
            tf.append(tuple(b + i for i in q))
            tm.append(1)
        mm = 0 if (kept % 3) else 2
        octa(x, y, z + 0.45 * h, r, 0.62 * h, mm)
        octa(x + rng.uniform(-0.3, 0.3) * r, y + rng.uniform(-0.3, 0.3) * r, z + 0.30 * h, 0.8 * r, 0.5 * h, mm)
    me_v = bpy.data.meshes.new("vegetation")
    me_v.from_pydata(tv, [], tf)
    me_v.validate()
    me_v.materials.append(leaf)
    me_v.materials.append(trunk)
    me_v.materials.append(leaf2)
    for p_, mi in zip(me_v.polygons, tm):
        p_.material_index = mi
    bpy.context.collection.objects.link(bpy.data.objects.new("vegetation", me_v))
    print("vegetation faces", len(me_v.polygons), "trees kept", kept, "of", len(trees), flush=True)

# ---------- 建筑（贴图立面）
B = json.load(open(BJ))["buildings"]
IDX = {r["id"]: r for r in json.load(open(os.path.join(ATL, "index.json")))}

base_mats = {}
for nm, col, rough in (("plinth", (0.55, 0.53, 0.50), 0.85), ("roof", (0.34, 0.335, 0.33), 0.92),
                       ("roofbox", (0.62, 0.63, 0.64), 0.8), ("pv", (0.08, 0.10, 0.16), 0.4),
                       ("tank", (0.72, 0.72, 0.70), 0.6)):
    base_mats[nm] = mat(nm, col, rough)
tex_mats = {}
for bid, rec in IDX.items():
    p = os.path.join(ATL, rec["atlas"])
    if not os.path.exists(p):
        continue
    m = bpy.data.materials.new(f"tex_b{bid:03d}")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(p)
    tex.interpolation = "Linear"
    uv = nt.nodes.new("ShaderNodeUVMap")
    nt.links.new(uv.outputs[0], tex.inputs[0])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.75
    tex_mats[bid] = m

v, f, fm, fuv = [], [], [], []
MATS = []


def midx(m):
    if m not in MATS:
        MATS.append(m)
    return MATS.index(m)


def quad(p0, p1, p2, p3, m, uvs=None):
    b = len(v)
    v.extend([p0, p1, p2, p3])
    f.append((b, b + 1, b + 2, b + 3))
    fm.append(midx(m))
    fuv.append(uvs or [(0, 0), (1, 0), (1, 1), (0, 1)])


def box(cx, cy, cz, sx, sy, sz, m, rot=0.0):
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
        fm.append(midx(m))
        fuv.append([(0, 0), (1, 0), (1, 1), (0, 1)])


FLOOR = 2.9
n_tex = 0
for bi, bd in enumerate(B):
    poly = np.array(bd["poly"], float)
    if len(poly) < 3:
        continue
    # 用地形栅格的中值覆盖 base_z（原值有 37/50 栋与地形差 >1.5 m）
    _ii = np.clip(((poly[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    _jj = np.clip(((poly[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    _zs = zmap[_ii, _jj]
    _zs = _zs[np.isfinite(_zs)]
    z0 = float(np.median(_zs)) - 0.15 if len(_zs) else float(bd["base_z"])
    H = max(bd["height"], 2.5)
    z1 = z0 + H
    ctr = poly.mean(0)
    tm = tex_mats.get(bd["id"])
    if tm:
        n_tex += 1

    # 退台：高层拆 2-3 段，逐段内收
    if H >= 45:
        tiers = [(0.0, 0.40, 0.0), (0.40, 0.72, 0.05), (0.72, 1.0, 0.10)]
    elif H >= 24:
        tiers = [(0.0, 0.62, 0.0), (0.62, 1.0, 0.06)]
    else:
        tiers = [(0.0, 1.0, 0.0)]

    for (t0, t1, sb) in tiers:
        pz0 = z0 + t0 * H
        pz1 = z0 + t1 * H
        tp = ctr + (poly - ctr) * (1.0 - sb)
        # 该段顶板
        for i in range(len(tp)):
            p, q = tp[i], tp[(i + 1) % len(tp)]
            bb = len(v)
            v.extend([(ctr[0], ctr[1], pz1), (p[0], p[1], pz1), (q[0], q[1], pz1)])
            f.append((bb, bb + 1, bb + 2))
            fm.append(midx(base_mats["roof"]))
            fuv.append([(0, 0), (1, 0), (0.5, 1)])
        for si in range(len(tp)):
            p, q = tp[si], tp[(si + 1) % len(tp)]
            d = q - p
            L = float(np.linalg.norm(d))
            if L < 0.5:
                continue
            u = d / L
            nout = np.array([u[1], -u[0]])
            if np.dot(nout, (p + q) / 2 - ctr) < 0:
                nout = -nout
            if tm:
                u0 = 0.5 * (si % 2)
                row = si // 2
                vtop = 1.0 - 0.5 * row
                vlow = 1.0 - 0.5 * (row + 1)
                quad((p[0], p[1], pz0), (q[0], q[1], pz0), (q[0], q[1], pz1), (p[0], p[1], pz1), tm,
                     [(u0, vlow + (vtop - vlow) * t0), (u0 + 0.5, vlow + (vtop - vlow) * t0),
                      (u0 + 0.5, vlow + (vtop - vlow) * t1), (u0, vlow + (vtop - vlow) * t1)])
            else:
                quad((p[0], p[1], pz0), (q[0], q[1], pz0), (q[0], q[1], pz1), (p[0], p[1], pz1),
                     base_mats["plinth"], None)
            # 该段女儿墙
            box((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, pz1, L, 0.40, 1.05, base_mats["roof"],
                math.atan2(u[1], u[0]))
        if t0 == 0.0:
            for si in range(len(tp)):
                p, q = tp[si], tp[(si + 1) % len(tp)]
                quad((p[0], p[1], z0), (q[0], q[1], z0), (q[0], q[1], z0 + 1.1), (p[0], p[1], z0 + 1.1),
                     base_mats["plinth"], None)

    if bd["area_m2"] > 150:
        r = random.Random(bd["id"])
        for _ in range(3 if bd["area_m2"] > 800 else 1):
            box(ctr[0] + r.uniform(-6, 6), ctr[1] + r.uniform(-6, 6), z1,
                r.uniform(2.5, 5), r.uniform(2.5, 4), r.uniform(2.0, 3.6), base_mats["roofbox"], r.uniform(0, 3.14))
        if bd["area_m2"] > 500 and H < 40:
            for row in range(3):
                for col in range(4):
                    box(ctr[0] + (col - 1.5) * 3.2 + r.uniform(-0.3, 0.3),
                        ctr[1] + (row - 1) * 2.6 + r.uniform(-0.3, 0.3),
                        z1 + 0.05, 2.6, 1.1, 0.10, base_mats["pv"], 0.0)
        if bd["area_m2"] > 600:
            box(ctr[0] + r.uniform(-5, 5), ctr[1] + r.uniform(-5, 5), z1, 2.2, 2.2, 2.4, base_mats["tank"], 0.0)

me = bpy.data.meshes.new("buildings_tex")
me.from_pydata(v, [], f)
me.validate()
for m in MATS:
    me.materials.append(m)
for p_, mi in zip(me.polygons, fm):
    p_.material_index = mi
uvl = me.uv_layers.new(name="UVMap")
for k, poly_ in enumerate(me.polygons):
    uvs = fuv[k]
    for j, li in enumerate(poly_.loop_indices):
        uvl.data[li].uv = uvs[min(j, len(uvs) - 1)]
bpy.context.collection.objects.link(bpy.data.objects.new("buildings_tex", me))
print("textured buildings", n_tex, "faces", len(me.polygons), flush=True)

sc = bpy.context.scene
cx, cy, z0c, half = 252.5, -11.5, -112.0, HALF
pos = {
    "sw": ((cx + 0.9 * half, cy - 1.25 * half, z0c + 0.95 * half), (cx, cy, z0c + 5)),
    "ne": ((cx - 0.95 * half, cy + 1.25 * half, z0c + 0.95 * half), (cx, cy, z0c + 5)),
    "top": ((cx + 0.001, cy, z0c + 2.4 * half), (cx, cy, z0c)),
    "detail": ((cx + 0.85 * 0.62 * half, cy - 1.15 * 0.62 * half, z0c + 0.42 * half), (cx, cy, z0c + 15)),
}
for kk, (pp, tt) in pos.items():
    cam = bpy.data.objects.get("cam_" + kk)
    if cam:
        cam.location = Vector(pp)
        cam.rotation_euler = (Vector(tt) - Vector(pp)).to_track_quat("-Z", "Y").to_euler()
try:
    sc.render.engine = "CYCLES"
    sc.cycles.samples = int(os.environ.get("HYB_SAMPLES", "64"))
    sc.cycles.use_denoising = True
except Exception as e:
    print("render cfg", e, flush=True)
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
print("TEXBUILD_OK")
