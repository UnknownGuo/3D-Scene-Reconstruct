"""Mesh validity in the *serialized* float32 coordinate system. Sheets are allowed."""

import numpy as np
import trimesh as tm


def verify(v, f, solid=False, parts=None):
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or not np.isfinite(v).all():
        raise ValueError("invalid vertex array")
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= len(v)
    ):
        raise ValueError("invalid face array")
    t = v[f].astype("f8")
    a = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    if not np.isfinite(a).all() or a.min() <= 1.0e-11:
        raise ValueError("degenerate triangle")
    # Index after exact position welding, without closing a seam by epsilon rounding.
    q = np.ascontiguousarray(v, "<f4").copy()
    q[q == 0] = 0.0
    _, remap = np.unique(q.view("V12").ravel(), return_inverse=True)
    w = remap.ravel()[f]
    ordered = np.ascontiguousarray(np.sort(w, axis=1), "<i4")
    if len(np.unique(ordered.view("V12").ravel())) != len(f):
        raise ValueError("duplicate triangle")
    u = w.ravel()
    y = np.roll(w, -1, axis=1).ravel()
    key = np.minimum(u, y).astype("i8") * len(v) + np.maximum(u, y)
    _, rev, count = np.unique(key, return_inverse=True, return_counts=True)
    ori = np.bincount(rev.ravel(), weights=np.sign(y - u))
    nonmanifold = int((count > 2).sum())
    flipped = int(((count == 2) & (ori != 0)).sum())
    if nonmanifold or flipped:
        raise ValueError(f"nonmanifold={nonmanifold} winding={flipped}")
    result = dict(
        triangles=len(f),
        vertices=len(v),
        area_m2=a.sum(),
        min_area_m2=a.min(),
        open_edges=int((count == 1).sum()),
        nonmanifold_edges=nonmanifold,
        inconsistent_edges=flipped,
        degenerate=0,
        duplicates=0,
    )
    if solid:
        if result["open_edges"]:
            raise ValueError("unclosed solid")
        if parts is None or sorted(np.unique(parts).tolist()) != list(range(5)):
            raise ValueError("missing body or wheels")
        volumes = []
        for i in range(5):
            mask = parts == i
            m = tm.Trimesh(v, f[mask], process=False)
            m.remove_unreferenced_vertices()
            if not m.is_volume or m.body_count != 1:
                raise ValueError("vehicle component is not a closed connected volume")
            volumes.append(float(m.volume))
        result.update(closed=True, body_and_four_wheels_m3=volumes)
    return result
