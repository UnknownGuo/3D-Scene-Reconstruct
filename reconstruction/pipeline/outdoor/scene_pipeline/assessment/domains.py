"""One fixed comparison domain per building. Distances and thresholds as in domains.py."""

import numpy as np
import shapely as sh
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..candidates.topology import project_roof
from .quality import near
from .sight import samples
from .support import feet


def robust_stats(v):
    if not len(v):
        return {"n": 0}
    return {
        "n": len(v),
        "med": float(np.median(v)),
        "p90": float(np.quantile(v, 0.9)),
        "p95": float(np.quantile(v, 0.95)),
        "maximum": float(np.max(v)),
        "mean_clipped_1m": float(np.minimum(v, 1.0).mean()),
        "m30": int((v <= 0.30).sum()),
        "m50": int((v <= 0.50).sum()),
        "m80": int((v <= 0.80).sum()),
    }


def spread(pick, degrees=8):
    rows = np.array([p["orientation"] for p in pick], float).reshape(-1, 3)
    return rows @ rows.T < np.cos(np.radians(degrees))


def raised_clues(X, roof):
    # Localized bumps separately, do not mask extensive high terraces.
    mask = np.zeros(len(X), bool)
    ii = np.flatnonzero(roof)
    if len(ii) < 24:
        return mask, []
    p = X[ii]
    _d, i = cKDTree(p[:, :2]).query(
        p[:, :2], k=min(45, len(p)), distance_upper_bound=1.60, workers=1
    )
    a = np.r_[p[:, 2], np.inf][i]
    n = (i < len(p)).sum(1)
    base = np.take_along_axis(np.sort(a), np.floor(0.25 * n)[:, None].astype("i"), axis=1).ravel()
    k = np.flatnonzero((n >= 14) & (p[:, 2] > base + 0.75))
    if not len(k):
        return mask, []
    sel = p[k]
    tree = cKDTree(sel[:, :2])
    neigh = tree.sparse_distance_matrix(tree, 0.55, output_type="coo_matrix")
    m, g = connected_components(neigh, directed=False)
    book = []
    for j in range(m):
        idx = k[g == j]
        y = p[idx]
        extent = np.ptp(y[:, :2], axis=0)
        if len(y) < 3 or max(extent) > 3.0 or np.prod(extent) > 3.0:
            continue
        # Sharp level transitions have equally high roof behind, unlike a compact raised island.
        ref = y.mean(0)
        nearby = np.flatnonzero(
            np.linalg.norm(p[:, :2] - ref[:2], axis=1) < max(1.9, max(extent) * 1.3)
        )
        same = nearby[abs(p[nearby, 2] - ref[2]) < 0.32]
        if len(same) > 2 * len(idx):
            continue
        mask[ii[idx]] = True
        book.append(
            {
                "center": ref,
                "extent": extent,
                "n": len(y),
                "rise_med": np.median(y[:, 2] - base[idx]),
                "state": "small raised cue, not classified as equipment",
            }
        )
    return mask, book


def fixed(q, t, points, rays):
    s, k = q["site"], q["oid"]
    cams, pick, X, N, D, normal_ok, data, meta = samples(q, points, rays)
    sup = (abs(D) < 0.25).astype("u1")
    oriented = spread(pick)
    supported = (sup & ((oriented.astype("u1") @ sup) > 0)).any(0)
    good = supported & normal_ok
    h, face = project_roof(q, X)
    floor = t(X[:, :2])
    z = X[:, 2]
    # Data that may describe an additional terrace remain in the roof domain.
    plausible = (
        np.isfinite(h)
        & (z > floor + 1.30)
        & (z > h - np.maximum(5.8, 0.22 * (h - floor)))
        & (z < h + 4.5)
    )
    roof = plausible & (abs(N[:, 2]) >= 0.50) & good
    wall = (abs(N[:, 2]) < 0.40) & good & (z > floor + 0.4) & (z < q["v"][:, 2].max() + 0.4)
    # Wall domain uses the original fixed 1.30 m guard band, restricted to spatially associated patches.
    ids, Q, d = near(q["v"], q["f"], X)
    wall &= d < 1.30
    foot = feet(q, t)
    vertical = wall.copy()
    # Facades are associated with the ground footprint. The measured vertical glass of
    # a light well inside the roof remains visible in a separate unmasked diagnostic.
    wall[vertical] = sh.dwithin(sh.points(X[vertical, :2]), foot.boundary, 1.50)
    raised, cues = raised_clues(X, roof)
    masks = {
        "roof": roof & ~raised,
        "wall": wall,
        "vertical_including_roof_units": vertical,
        "roof_with_cues": roof,
        "cues": raised,
        "raw": ((z > floor + 0.4) & np.isfinite(h)),
        "strong": supported,
    }
    measured = abs(D[:, roof | wall])
    usable = measured[measured < 0.25]
    noise = float(1.4826 * np.median(usable)) if len(usable) else None
    desc = {
        "id": k,
        "site": s,
        "fixed_samples": meta,
        "n_total": len(X),
        "n_supported": int(supported.sum()),
        "n_normal": int(good.sum()),
        "n_groups": {z: int(b.sum()) for z, b in masks.items()},
        "noise_m": noise,
        "cues": cues,
        "n_views": len(pick),
        "sensor": "training depth maps; 24 cm volume means; >=2 views >=8 degrees within 25 cm and local PCA",
    }
    desc.update(n_cameras=len(cams), views=[dict(e, name=cams[e["i"]]["name"]) for e in pick])
    return {
        "q": q,
        "t": t,
        "foot": foot,
        "pick": pick,
        "cams": cams,
        "X": X,
        "N": N,
        "D": D,
        "data": data,
        "h": h,
        "face": face,
        "masks": masks,
        "sup": sup,
        "description": desc,
        "old": (ids, Q, d),
    }


def shape_stats(q, c, values=None):
    ids, Q, d = values if values is not None else near(q["v"], q["f"], c["X"])
    masks = c["masks"]
    result = {k: robust_stats(d[m]) for k, m in masks.items()}
    m = masks["wall"]
    result["wall_xy"] = robust_stats(np.linalg.norm(Q[m, :2] - c["X"][m, :2], axis=1))
    roof = masks["roof"]
    p = c["X"][roof]
    h, _ii = project_roof(q, p)
    result["roof_height"] = dict(
        **robust_stats(abs(p[:, 2] - h)[np.isfinite(h)]), no_surface=int((~np.isfinite(h)).sum())
    )
    result["overall"] = robust_stats(d[masks["roof"] | m])
    return result, ids, Q, d
