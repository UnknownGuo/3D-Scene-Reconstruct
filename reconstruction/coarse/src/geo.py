"""CPU orthographic z-buffer for verification and scene previews."""

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely as sh

from common import Scene, base, decode, ensure, save, verify_faces


@lru_cache(None)
def native():
    fn = ctypes.CDLL(str(Path(os.environ.get("COARSE_RASTER", "work/tri.so")).resolve())).raster
    fn.restype = None
    fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4
    return fn


def draw(w, h, xyz, faces):
    v = np.ascontiguousarray(xyz, "f4")
    f = np.ascontiguousarray(faces, "i4")
    ids = np.full((h, w), -1, np.int32)
    z = np.full((h, w), np.inf, "f4")
    if len(f):
        verify_faces(v, f)
        native()(h, w, len(f), v.ctypes.data, f.ctypes.data, ids.ctypes.data, z.ctypes.data)
    return ids, z


def join(s, keys=("terrain", "buildings", "trees", "vehicles")):
    vv = []
    ff = []
    cid = []
    oid = []
    rows = []
    n = 0
    for k in keys:
        for ob, v, f, part in decode(s, k):
            vv.append(v)
            ff.append(f + n)
            cid.append(np.full(len(f), ob["cat"], "u1"))
            oid.append(np.full(len(f), len(rows), "i4"))
            rows.append(ob)
            n += len(v)
    if not vv:
        return np.empty((0, 3), "f4"), np.empty((0, 3), "i4"), np.empty(0, "u1"), np.empty(0, "i4"), []
    return np.vstack(vv), np.vstack(ff), np.concatenate(cid), np.concatenate(oid), rows


def bird(s, keys, g):
    v, f, c, oid, rows = join(s, keys)
    q = v.astype(float)
    q[:, :2] = (q[:, :2] - g.origin) / g.s
    offset = 100.0 + v[:, 2].max(initial=0.0)
    q[:, 2] = offset - q[:, 2]
    ids, z = draw(g.w, g.h, q, f)
    m = ids >= 0
    cat = np.full(g.shape, 255, "u1")
    cat[m] = c[ids[m]]
    return m, cat, np.where(m, offset - z, np.nan)


def test_ground(s):
    g, d = base(s)
    data = np.load(s.work / "ground.npz")
    m, cat, z = bird(s, ["terrain"], g)
    summary = dict(
        ground_cells=int(m.sum()),
        outside=int((m & ~d["valid"]).sum()),
        missed=int((~m & data["domain"]).sum()),
        extra=int((m & ~data["domain"]).sum()),
        bad_labels=int((cat != data["cat"]).sum()),
    )
    print("raw ground check", summary)
    ensure(not any(n for k, n in summary.items() if k != "ground_cells"), "ground verification")
    np.savez(s.work / "floor.npz", z=z)
    save(s.work / "floor_check.json", summary)


def sample(s, x):
    # Height on the actual triangle, including at the corners of large planar patches.
    result = np.full(len(x), np.nan)
    for meta, v, f, _ in decode(s, "terrain"):
        a = v[:, :2]
        idx = np.where(((x >= a.min(0) - 1e-5) & (x <= a.max(0) + 1e-5)).all(1) & np.isnan(result))[0]
        if not idx.size:
            continue
        pts = sh.points(x[idx])
        polys = sh.polygons(a[f])
        i, j = sh.STRtree(polys).query(pts, predicate="intersects")
        if not i.size:
            continue
        b = v[f[j]].astype("f8")
        n = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
        result[idx[i]] = b[:, 0, 2] - (n[:, :2] * (x[idx[i]] - b[:, 0, :2])).sum(1) / n[:, 2]
    return result


if __name__ == "__main__":
    test_ground(Scene())
