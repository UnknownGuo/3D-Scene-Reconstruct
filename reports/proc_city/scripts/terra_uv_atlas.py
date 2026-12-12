import glob
import json
import os
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
BJ, OUT = argv[0], argv[1]
N = int(argv[2]) if len(argv) > 2 else 128
CELL = int(argv[3]) if len(argv) > 3 else 512
os.makedirs(OUT, exist_ok=True)

B = json.load(open(BJ))["buildings"]
deps = bpy.context.evaluated_depsgraph_get()
blocks = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Block")]
bnames = {o.name for o in blocks}
print("buildings", len(B), "blocks", len(blocks), flush=True)

import collections
PHOTO_IDX = {}
for p in glob.glob("/Users/unknown_guo/.hermes/cache/scratch/3dsc/texA_small/*.jpg"):
    PHOTO_IDX[os.path.basename(p)] = p
print("textures", len(PHOTO_IDX), flush=True)

img_cache = collections.OrderedDict()
MAXC = 10
ob_cache = {}
slot_cache = {}


def prep(obj):
    if obj.name in ob_cache:
        return ob_cache[obj.name]
    me = obj.data
    n_loop = len(me.loops)
    uv = np.empty(n_loop * 2, np.float32)
    uvl = me.uv_layers.active
    if uvl is None:
        ob_cache[obj.name] = None
        return None
    uvl.data.foreach_get("uv", uv)
    uv = uv.reshape(n_loop, 2)
    # 每个多边形 -> (loop_start, loop_total)
    starts = np.empty(len(me.polygons), np.int32)
    totals = np.empty(len(me.polygons), np.int32)
    mats = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", starts)
    me.polygons.foreach_get("loop_total", totals)
    me.polygons.foreach_get("material_index", mats)
    ob_cache[obj.name] = (uv, starts, totals, mats)
    return ob_cache[obj.name]


def slot_px(obj, mi):
    key = (obj.name, mi)
    if key in slot_cache:
        return slot_cache[key]
    px = None
    if mi < len(obj.material_slots):
        mm = obj.material_slots[mi].material
        if mm and mm.use_nodes:
            texn = next((n for n in mm.node_tree.nodes if n.type == "TEX_IMAGE" and n.image), None)
            if texn is not None:
                px = load_px(texn.image)
    slot_cache[key] = px
    return px


def load_px(im):
    nm = im.name
    if nm in img_cache:
        img_cache.move_to_end(nm)
        return img_cache[nm]
    base = os.path.basename(im.filepath) or (nm if nm.endswith(".jpg") else nm + ".jpg")
    p = PHOTO_IDX.get(base)
    if p is None:
        return None
    small = bpy.data.images.load(p, check_existing=True)
    w, h = small.size
    if w == 0:
        return None
    px = np.array(small.pixels[:], np.float32).reshape(h, w, 4)[..., :3]
    img_cache[nm] = px
    if len(img_cache) > MAXC:
        img_cache.popitem(last=False)
    return px


def sample(px, uv):
    h, w = px.shape[:2]
    x = int(np.clip(uv[0] % 1.0, 0, 0.999) * w)
    y = int(np.clip(uv[1] % 1.0, 0, 0.999) * h)
    return px[y, x]


index = []
for bd in B:
    poly = np.array(bd["poly"], float)
    if len(poly) < 3:
        continue
    z0 = bd["base_z"]
    z1 = z0 + max(bd["height"], 2.5)
    ctr = poly.mean(0)
    atlas = np.full((CELL * 2, CELL * 2, 3), 0.5, np.float32)
    cells = {}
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
        mask = np.zeros((N, N), bool)
        for iy in range(N):
            t = (iy + 0.5) / N
            base = p + (q - p) * t
            for ix in range(N):
                z = z0 + (z1 - z0) * ((ix + 0.5) / N)
                org = (base[0] + nout[0] * 3.0, base[1] + nout[1] * 3.0, z)
                ok, loc, nor, idx, obj, mt = bpy.context.scene.ray_cast(deps, org, (-nout[0], -nout[1], 0.0))
                if not ok or obj.name not in bnames:
                    continue
                cache = prep(obj)
                if cache is None:
                    continue
                uva, starts_, totals_, mats_ = cache
                if idx >= len(starts_):
                    continue
                st = int(starts_[idx]); tot = int(totals_[idx])
                uv = uva[st:st + tot].mean(0)
                px = slot_px(obj, int(mats_[idx]))
                if px is None:
                    continue
                tile[iy, ix] = sample(px, uv)
                mask[iy, ix] = True
        # 未命中处用最近有效像素填充
        if mask.any() and (~mask).any():
            ys, xs = np.mgrid[0:N, 0:N]
            vy, vx = np.where(mask)
            flat_y = ys[~mask]
            flat_x = xs[~mask]
            dist = (flat_y[:, None] - vy[None, :]) ** 2 + (flat_x[:, None] - vx[None, :]) ** 2
            near = dist.argmin(1)
            tile[flat_y, flat_x] = tile[vy[near], vx[near]]
        cov = float(mask.mean())
        cells[si] = dict(coverage=round(cov, 3))
        cy, cx = (si // 2) * CELL, (si % 2) * CELL
        up = np.repeat(np.repeat(tile, CELL // N, 0), CELL // N, 1)
        if up.shape[0] != CELL:
            up = np.array([[0.5, 0.5, 0.5]])
        atlas[cy:cy + CELL, cx:cx + CELL] = up
    fn = f"b{bd['id']:03d}.jpg"
    img = bpy.data.images.new(f"atl{bd['id']}", CELL * 2, CELL * 2, alpha=False)
    flat = np.concatenate([atlas[::-1], np.ones((CELL * 2, CELL * 2, 1), np.float32)], 2).reshape(-1)
    img.pixels = flat.tolist()
    img.filepath_raw = os.path.join(OUT, fn)
    img.file_format = "JPEG"
    img.save()
    index.append(dict(id=bd["id"], atlas=fn, cells=cells,
                      rect=[float(poly[:, 0].min()), float(poly[:, 1].min()),
                            float(poly[:, 0].max()), float(poly[:, 1].max())]))
    print("wrote", fn, cells, flush=True)

json.dump(index, open(os.path.join(OUT, "index.json"), "w"), indent=1)
print("TERRA_ATLAS_OK", len(index))
