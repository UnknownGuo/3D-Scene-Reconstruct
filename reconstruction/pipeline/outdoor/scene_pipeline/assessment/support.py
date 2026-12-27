"""Contact, occupancy and support. Constants from foundation_fit, ground, seat and overlap."""

from collections import Counter

import numpy as np
import shapely as sh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..candidates.topology import edges, normal
from .quality import f32, require_candidate


def rim_groups(v, f):
    n = normal(v, f)
    # Downward faces include soffits and lower caps. Isolate connected patches
    # for inspection instead of treating every overhang as a ground footprint.
    ids = np.flatnonzero(n[:, 2] < -0.025 * np.linalg.norm(n, axis=1))
    g = f[ids]
    e, i, c = edges(g)
    pp = np.argsort(i)
    fork = np.flatnonzero(np.diff(i[pp]) == 0)
    x, y = pp[fork] // 3, pp[fork + 1] // 3
    m, labels = connected_components(
        coo_matrix((np.ones(len(x)), (x, y)), shape=(len(g),) * 2), directed=False
    )
    _top, k = np.unique(i, return_index=True)
    border = labels[k[c == 1] // 3]
    for j in range(m):
        group = ids[labels == j]
        rim = e[c == 1][border == j]
        if len(rim):
            yield group, rim


def samples(v, rim, step=0.20):
    a, b = v[rim.T]
    count = np.maximum(1, np.ceil(np.linalg.norm((b - a)[:, :2], axis=1) / step).astype(int))
    i = np.repeat(np.arange(len(a)), count)
    t = (np.arange(len(i)) - np.repeat(np.cumsum(count) - count, count) + 0.5) / count[i]
    return a[i] + (b[i] - a[i]) * t[:, None]


def classify(v, f, ground):
    out = []
    minv = v[:, 2].min()
    a = normal(v, f)[:, 2]
    for group, rim in rim_groups(v, f):
        p = samples(v, rim)
        qq = ground.query(p[:, :2])
        z = qq["z"]
        delta = p[:, 2] - z
        finite = np.isfinite(delta)
        rz = np.quantile(p[:, 2], [0, 0.5, 1])
        area = -a[group].sum() * 0.5
        low = rz[0] - minv < 0.85 or (finite.any() and np.nanquantile(delta, 0.1) < 0.25)
        k = {
            "n": len(p),
            "covered": int(finite.sum()),
            "area": area,
            "low_z": rz.tolist(),
            "adjacent_to_low": bool(low),
            "edge_count": len(rim),
        }
        if finite.any():
            k.update(
                dict(
                    zip(
                        ("min", "p10", "p50", "p90", "max"),
                        np.nanquantile(delta, [0, 0.10, 0.5, 0.90, 1]).tolist(),
                    )
                )
            )
            k.update(
                n_gaps=int((delta > 0.01).sum()),
                n_above25=int((delta > 0.25).sum()),
                n_below25=int((delta < -0.25).sum()),
                evidence=Counter(qq["evidence"][finite].tolist()),
            )
        out.append((group, rim, k))
    return out


def breakpoints(v, rim, t):
    a, b = v[rim.T]
    uv = v[:, :2] * 2
    coord = np.c_[uv, uv[:, 0] - uv[:, 1], uv[:, 0] + uv[:, 1]]
    X, Y = coord[rim.T]
    ids = [np.arange(len(rim))] * 2
    alpha = [np.zeros(len(rim)), np.ones(len(rim))]
    for d in range(coord.shape[1]):
        lo = np.minimum(X[:, d], Y[:, d])
        hi = np.maximum(X[:, d], Y[:, d])
        begin = np.floor(lo).astype("i") + 1
        end = np.ceil(hi).astype("i")
        N = np.maximum(0, end - begin)
        it = np.repeat(np.arange(len(N)), N)
        if not len(it):
            continue
        tick = begin[it] + np.arange(len(it)) - np.repeat(np.cumsum(N) - N, N)
        tx = (tick - X[it, d]) / (Y[it, d] - X[it, d])
        ok = (tx > 1.0e-10) & (tx < 1.0 - 1.0e-10)
        ids.append(it[ok])
        alpha.append(tx[ok])
    i = np.concatenate(ids)
    s = np.concatenate(alpha)
    # Include every interval midpoint so an unsupported span cannot pass on endpoints alone.
    order = np.lexsort((s, i))
    ix = i[order]
    ss = s[order]
    right = np.flatnonzero((ix[1:] == ix[:-1]) & (np.diff(ss) > 1e-10)) + 1
    i = np.r_[i, ix[right]]
    s = np.r_[s, (ss[right] + ss[right - 1]) * 0.5]
    xyz = a[i] + (b[i] - a[i]) * s[:, None]
    floor = t(xyz[:, :2], side="low")
    require_candidate(np.isfinite(floor).all(), "rim out of domain")
    return i, s, xyz, floor


def closure(q, t):
    result = []
    for mode, cast in [("f64", lambda v: v), ("f32", f32)]:
        v, f = cast(q["v"]), q["f"]
        rims = [x for _, x, d in classify(v, f, t) if d["adjacent_to_low"] and d["area"] > 1.0e-7]
        require_candidate(rims, "ground supports")
        rim = np.vstack(rims)
        _ii, _ss, xy, z = breakpoints(v, rim, t)
        gap = xy[:, 2] - z
        result.append(
            {
                "mode": mode,
                "n": len(z),
                "segments": len(rim),
                "gap_max": gap.max(),
                "above1cm": int((gap > 0.01).sum()),
            }
        )
    return {
        "status": "seated",
        "worst": max(x["gap_max"] for x in result),
        "samples": sum(x["n"] for x in result),
        "detail": result,
    }


def feet(q, t):
    f, v = q["f"], q["v"]
    low = [g for g, r, o in classify(v, f, t) if o["adjacent_to_low"] and o["area"] > 1.0e-7]
    if not low:
        return sh.Polygon()
    points = v[f[np.concatenate(low)], :2]
    return sh.union_all(sh.polygons(points))


def materials(geom, t):
    result = {"queried": 0, "road": 0, "wet": 0}
    if geom.is_empty or geom.area < 0.0001:
        return result
    a, b, c, d = geom.bounds
    # In Outdoor even valid open water has inferred elevation. Count all claimed
    # water, retaining the evidence breakdown and the observed-road policy.
    xs, ys = np.arange(a + 0.075, c, 0.15), np.arange(b + 0.075, d, 0.15)
    proof = Counter()
    material = Counter()
    for i in range(0, len(ys), 64):
        xy = np.stack(np.meshgrid(xs, ys[i : i + 64]), axis=-1).reshape(-1, 2)
        p = xy[sh.contains_xy(geom, *xy.T)]
        if not len(p):
            continue
        info = t.query(p)
        mat = info["mat"]
        stat = info["evidence"]
        proof.update(stat.tolist())
        material.update(mat.tolist())
        result["queried"] += len(p)
        result["road"] += int(np.sum((stat == "observed") & (mat == "asphalt")))
        result["wet"] += int(np.sum(mat == "water"))
    result.update(proof=dict(proof), material=dict(material))
    return result


def footprint(q, c):
    t = c["t"]
    if "foot" not in c:
        c["foot"] = feet(c["q"], t)
    old = c["foot"]
    now = feet(q, t)
    a = now.difference(old)
    b = old.difference(now)
    return {
        "old": old.area,
        "new": now.area,
        "added": a.area,
        "retracted": b.area,
        "added_ground": materials(a, t),
        "released": materials(b, t),
    }
