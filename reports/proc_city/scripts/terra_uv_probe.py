import json
import os
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
BJ = argv[0]
BID = int(argv[1])
OUT = argv[2]
N = int(argv[3]) if len(argv) > 3 else 96

B = {b["id"]: b for b in json.load(open(BJ))["buildings"]}
bd = B[BID]
poly = np.array(bd["poly"], float)
z0 = bd["base_z"]
z1 = z0 + bd["height"]
print("building", BID, "z", round(z0, 1), round(z1, 1), "H", round(bd["height"], 1))

deps = bpy.context.evaluated_depsgraph_get()
blocks = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Block")]
print("blocks", len(blocks))

img_cache = {}
import glob
PHOTO_IDX = {}
for _p in glob.glob("/Users/unknown_guo/.hermes/cache/scratch/3dsc/terraA/*/*.jpg"):
    PHOTO_IDX[os.path.basename(_p)] = _p
print("tex index", len(PHOTO_IDX), flush=True)


def ensure_loaded(im):
    w, h = im.size
    if w > 0 and h > 0:
        return True
    p = PHOTO_IDX.get(os.path.basename(im.filepath)) or PHOTO_IDX.get(im.name)
    if not p:
        return False
    im.filepath = p
    try:
        im.reload()
    except Exception:
        return False
    w, h = im.size
    return w > 0 and h > 0


def sample_uv(img_name, uv):
    im = img_cache.get(img_name)
    if im is None:
        im = bpy.data.images.get(img_name)
        if im is None:
            return None
        if not ensure_loaded(im):
            return None
        w, h = im.size
        px = np.array(im.pixels[:], np.float32).reshape(h, w, 4)
        img_cache[img_name] = px
        im_ = px
    else:
        im_ = im
    h, w = im_.shape[:2]
    x = int(np.clip(uv[0] % 1.0, 0, 0.999) * w)
    y = int(np.clip(uv[1] % 1.0, 0, 0.999) * h)
    return im_[y, x, :3]


ctr = poly.mean(0)
res = {}
for si in range(min(4, len(poly))):
    p, q = poly[si], poly[(si + 1) % len(poly)]
    d = q - p
    L = float(np.linalg.norm(d))
    if L < 1.0:
        continue
    u = d / L
    nout = np.array([u[1], -u[0]])
    if np.dot(nout, (p + q) / 2 - ctr) < 0:
        nout = -nout
    tile = np.full((N, N, 3), 0.5, np.float32)
    hits = 0
    for iy in range(N):
        t = (iy + 0.5) / N
        base = p + (q - p) * t
        z = z0 + (z1 - z0) * ((iy + 0.5) / N)
        for ix in range(N):
            tt = (ix + 0.5) / N
            X = base[0], base[1], z0 + (z1 - z0) * tt
            origin = (X[0] + nout[0] * 3.0, X[1] + nout[1] * 3.0, X[2])
            ok, loc, nor, idx, obj, mat = bpy.context.scene.ray_cast(
                deps, origin, (-nout[0], -nout[1], 0.0))
            if not ok or obj.name not in [b.name for b in blocks]:
                continue
            me = obj.data
            poly3 = me.polygons[idx]
            uvl = me.uv_layers.active
            if uvl is None:
                continue
            # 取最近顶点环的 UV 平均
            uvs = [uvl.data[li].uv[:] for li in poly3.loop_indices]
            uv = np.mean(np.array(uvs), axis=0)
            mat_i = poly3.material_index
            if mat_i >= len(obj.material_slots):
                continue
            m = obj.material_slots[mat_i].material
            if not m or not m.use_nodes:
                continue
            tex = next((n for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image), None)
            if tex is None:
                continue
            c = sample_uv(tex.image.name, uv)
            if c is None:
                continue
            tile[iy, ix] = c
            hits += 1
    res[si] = hits
    print("side", si, "hits", hits, "of", N * N, flush=True)
    img = bpy.data.images.new(f"side{si}", N, N, alpha=False)
    flat = np.concatenate([tile[::-1], np.ones((N, N, 1), np.float32)], axis=2).reshape(-1)
    img.pixels = flat.tolist()
    img.filepath_raw = os.path.join(OUT, f"b{BID:03d}_side{si}.png")
    img.file_format = "PNG"
    img.save()

print("TERRA_UV_OK", res)
