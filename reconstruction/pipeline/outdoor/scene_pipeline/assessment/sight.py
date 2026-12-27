"""Freeze the sight.py camera pool and depth chips before any LoD2.2 trial.

All frame names are from the modeling split. The internal primary/review labels
serve coverage diagnostics only. Depth samples use unscaled camera-axis metres.
"""

import hashlib
from collections import defaultdict
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from ..candidates.topology import need


def bbox(q):
    return np.array([q["v"].min(0), q["v"].max(0)])


def proj(x, c):
    a = ((x - c["C"]) @ np.array(c["R"]).T) @ np.array(c["K"]).T
    return a[:, :2] / np.maximum(a[:, 2:], 0.01) - 0.5, a[:, 2]


def label(n):
    return "review" if hashlib.sha256(("cover-v1|" + n).encode()).digest()[0] < 64 else "primary"


def camera_list(box, cams):
    # Match upstream deterministic split by name; maximize coverage, resolution
    # and angular spread against an unchanged reference box before seeing any trial.
    low, high = box
    d = high - low
    center = (high + low) / 2
    corners = np.array(
        list(product(*zip(low - np.r_[0.75, 0.75, 0.4], high + np.r_[0.75, 0.75, 4.5])))
    )
    probe = (
        low
        + np.array(list(product([0.12, 0.37, 0.63, 0.88], [0.12, 0.37, 0.63, 0.88], [0.45, 0.91])))
        * d
    )
    pick = []
    views = defaultdict(list)
    for i, c in enumerate(cams):
        ray = np.asarray(c["C"]) - center
        length = np.linalg.norm(ray)
        if not length:
            continue
        nav = ray / length
        uv, z = proj(probe, c)
        h, w = c["shape"]
        usable = (
            (z > 1) & (uv[:, 0] >= 3) & (uv[:, 1] >= 3) & (uv[:, 0] < w - 3) & (uv[:, 1] < h - 3)
        )
        if usable.sum() < 3:
            continue
        pix, _zz = proj(corners, c)
        a, b = (np.floor(pix.min(0)), np.ceil(pix.max(0)))
        x, y = np.clip(a.astype(int), 1, [w - 2, h - 2])
        r, s = np.clip(b.astype(int), 1, [w - 2, h - 2])
        if r - x < 6 or s - y < 6:
            continue
        scale = float(c["K"][0][0] / max(np.median(z[usable]), 1.0))
        # Same samples for every candidate. No depth or semantic score in the choice.
        views[label(c["name"])].append((i, nav, scale, usable, (int(x), int(y), int(r), int(s))))
    for role, jmax in [("primary", 14), ("review", 5)]:
        selected = []
        h = np.zeros(len(probe))
        pool = views[role]
        while pool and len(selected) < jmax:

            def merit(v, selected=selected, h=h):
                _i, nav, pix, vis, _crop = v
                diversity = min([np.linalg.norm(nav - q) for q in selected] or [1.0])
                return (
                    (vis / (0.45 + h)).mean() ** 0.7
                    * min(80.0, pix) ** 0.6
                    * (0.25 + min(1.0, diversity * 3.0))
                )

            j = max(range(len(pool)), key=lambda x: merit(pool[x]))
            i, nav, pixels, visible, crop = pool.pop(j)
            selected.append(nav)
            h += visible
            x, y, r, s = crop
            stride = max(1, int(np.ceil(np.sqrt((r + 1 - x) * (s + 1 - y) / 15000.0))))
            pick.append(
                {
                    "i": i,
                    "role": role,
                    "box": crop,
                    "stride": stride,
                    "ppm": pixels,
                    "orientation": nav,
                }
            )
    return pick


def voxels(p0, step=0.24):
    p0 = np.asarray(p0, dtype=float)
    need(p0.ndim == 2 and p0.shape[1] == 3 and np.isfinite(p0).all(), "invalid fused XYZ")
    if not len(p0):
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0), np.empty(0, dtype=bool)
    # Voxel centroids and local principal directions. Equal weight per occupied volume.
    g = np.floor(p0 / step).astype("i8")
    g -= g.min(0)
    r = g.max(0) + 1
    keys = g @ [1, r[0], r[0] * r[1]]
    _uniq, i, c = np.unique(keys, return_inverse=True, return_counts=True)
    p = np.array([np.bincount(i.ravel(), weights=x) / c for x in p0.T]).T
    if len(p) > 65000:
        ii = np.random.default_rng(871).choice(len(p), size=65000, replace=False)
        p = p[ii]
        c = c[ii]
    n = np.zeros_like(p)
    ok = np.zeros(len(p), bool)
    if len(p) > 8:
        dist, index = cKDTree(p).query(p, k=9, workers=1)
        v = p[index]
        v -= v.mean(1, keepdims=True)
        w, R = np.linalg.eigh(v.transpose(0, 2, 1) @ v)
        n = R[:, :, 0]
        ok = (dist[:, 8] < 1.15) & (w[:, 0] < 0.25 * w[:, 1]) & (w[:, 1] > 0.09 * w[:, 2])
    return p, n, c, ok


def stable(D, x, y):
    z = D[y, x]
    ok = np.zeros(len(z), "u1")
    for i, j in product(range(-1, 2), repeat=2):
        a = D[y + j, x + i]
        with np.errstate(invalid="ignore"):
            ok += np.isfinite(a) & (a > 1) & (abs(a - z) < 0.4)
    return np.isfinite(z) & (z > 1) & (ok >= 4)


def chip(entry, c, D):
    x, y, r, s = entry["box"]
    step = entry["stride"]
    xx, yy = np.meshgrid(np.arange(x, r + 1, step), np.arange(y, s + 1, step))
    z = D[yy, xx].astype("f4")
    mask = stable(D, xx.reshape(-1), yy.reshape(-1)).reshape(z.shape)
    z[~mask] = np.nan
    return z


def point_tags(c, D, p):
    if not len(p):
        return np.zeros(0, "f4")
    uv, z = proj(p, c)
    x, y = np.rint(uv.T).astype("i8")
    h, w = D.shape
    m = np.flatnonzero((z > 1) & (x > 0) & (y > 0) & (x < w - 1) & (y < h - 1))
    valid = m[stable(D, x[m], y[m])]
    out = np.full(len(p), np.nan, "f4")
    out[valid] = D[y[valid], x[valid]] - z[valid]
    return out


def samples(q, points, rays):
    cams = list(rays["cameras"])
    seen = set()
    for camera in cams:
        need(camera["role"] == "modeling", "non-model frame")
        need(camera["name"] not in seen, "duplicate model frame")
        seen.add(camera["name"])
        K, R, C = (np.asarray(camera[k], float) for k in ("K", "R", "C"))
        need(
            K.shape == R.shape == (3, 3)
            and C.shape == (3,)
            and np.isfinite(C).all()
            and np.isfinite(R).all()
            and np.isfinite(K).all()
            and K[0, 0] > 0
            and K[1, 1] > 0
            and np.array_equal(K[2], [0, 0, 1])
            and np.linalg.det(K) > 0
            and np.linalg.det(R) > 0
            and np.allclose(R @ R.T, np.eye(3)),
            "invalid modeling camera",
        )
        need(len(camera["shape"]) == 2 and min(camera["shape"]) > 0, "invalid camera dimensions")
    pick = camera_list(bbox(q), cams)
    p, n, count, normal_ok = voxels(points)
    X, N = (a.astype("f4").astype(float) for a in (p, n))
    data = {}
    D = np.empty((len(pick), len(X)), "f4")
    for j, e in enumerate(pick):
        camera = cams[e["i"]]
        depth = np.asarray(rays["depth"](camera))
        need(
            depth.shape == tuple(camera["shape"]) and depth.dtype.kind == "f",
            "model depth dimensions/type",
        )
        data[f"z{j:d}"] = chip(e, camera, depth)
        D[j] = point_tags(camera, depth, X)
        del depth
    fixed = {
        "raw_points": len(points),
        "points": len(X),
        "represented_points": int(count.sum()),
        "rays": sum(int(np.isfinite(a).sum()) for a in data.values()),
        "sampled_pixels": sum(a.size for a in data.values()),
    }
    return cams, pick, X, N, D, normal_ok, data, fixed
