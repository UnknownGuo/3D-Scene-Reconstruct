"""Read numerical geometry from the frozen scene without loading its UI, running scripts or saving it."""

import json
import os
from pathlib import Path

import bpy
import numpy as np

p = Path(os.environ["UPSTREAM"]).resolve()
job = json.loads(Path("job.json").read_text())


def path(n):
    k = job["base"][n]
    f = (p / k).resolve()
    assert k in job["files"] and f.is_relative_to(p)
    return f


bpy.ops.wm.open_mainfile(filepath=str(path("V5.blend")), use_scripts=False, load_ui=False)
bpy.context.view_layer.update()
inventory = {r["id"] for r in json.loads(path("inventory.json").read_text())}
a = np.load(path("land.npz"))
s = a["src"]
w = a["w"]
H, W = s.shape
land = np.full((s.size, 2, 3, 3), np.nan, "f")
water = np.full_like(land, np.nan)
collected = {}
seen = set()
others = []
shore = []
shore_source = []
for ob in bpy.context.scene.objects:
    if ob.type != "MESH":
        continue
    k = ob.get("uid", ob.name)
    m = ob.data
    M = np.array(ob.matrix_world)
    v = np.empty((len(m.vertices), 3), "f")
    m.vertices.foreach_get("co", v.ravel())
    m.calc_loop_triangles()
    f = np.empty((len(m.loop_triangles), 3), "i")
    m.loop_triangles.foreach_get("vertices", f.ravel())
    if k in inventory:
        assert k not in seen
        collected[k + "_v"] = v
        collected[k + "_f"] = f
        collected[k + "_M"] = M
        seen.add(k)
    elif ob["cls"] == "shore":
        # A shoreline is not a grid sample: retain its triangles separately for replay.
        assert ob["role"] == "water_land_seam" and ob["evidence"] == "land.npz"
        assert ob["source"] in ("inferred", "placeholder")
        t = (v @ M[:3, :3].T + M[:3, 3])[f]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        assert len(t) == len(m.polygons) > 0 and np.isfinite(t).all()
        assert (n[:, 2] == 0).all() and (np.linalg.norm(n, axis=1) >= 1e-9).all()
        shore.append(t.astype("f"))
        shore_source.append(np.full(len(t), 2 if ob["source"] == "inferred" else 4, "u1"))
    else:
        assert ob["cls"] in ("water", "terrain", "vegetation")
        t = (v @ M[:3, :3].T + M[:3, 3])[f].reshape(-1, 2, 3, 3)
        x, y = np.floor(t.mean((1, 2))[:, :2] * 2).astype(int).T
        assert (x >= 0).all() and (x < W).all() and (y >= 0).all() and (y < H).all()
        b = water if ob["cls"] == "water" else land
        ii = y * W + x
        assert len(np.unique(ii)) == len(ii) and np.isnan(b[ii]).all()
        b[ii] = t
assert inventory == seen
assert np.array_equal(np.isfinite(land).all((1, 2, 3)), s.ravel() > 0)
assert np.array_equal(np.isfinite(water).all((1, 2, 3)), w.ravel() > 0)
wet = np.flatnonzero(w)
assert sum(map(len, shore)) == bpy.context.scene.get("shore_faces", 0)
if shore:
    collected["shore"] = np.concatenate(shore)
    collected["shore_source"] = np.concatenate(shore_source)
np.savez_compressed(
    "original.npz", land=land, water=water[wet].reshape(-1, 3, 3), wc=np.repeat(wet, 2), **collected
)
print("READ", job["id"], len(seen), len(wet), np.sum(s > 0), flush=True)
