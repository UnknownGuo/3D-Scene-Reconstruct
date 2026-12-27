"""Build continuous roofs from supported lower envelopes and measured valley clips.

This ports the product lattice, short.collapse and more.alternative computations.
All data are supplied by the caller, including the measured compound hypotheses.
"""

import numpy as np
import shapely as sh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .adjustments import compact
from .panels import Shell, attach, edges
from .topology import need, normal

MODES = ("learn", "learn_valley", "compound", "compound_valley")


def exposure(c):
    """Use the actual eave with its registered knots, including collinear ones."""
    return c["lid"][0]


def robust_stats(v):
    if not len(v):
        return {"n": 0}
    return {
        "n": len(v),
        "med": float(np.median(v)),
        "p90": float(np.quantile(v, 0.9)),
        "p95": float(np.quantile(v, 0.95)),
        "mean_clipped_1m": float(np.minimum(v, 1.0).mean()),
        "m30": int((v <= 0.30).sum()),
        "m50": int((v <= 0.50).sum()),
        "m80": int((v <= 0.80).sum()),
    }


def collapse(v, f, tol):
    close = cKDTree(v).query_pairs(tol, output_type="ndarray")
    if len(close):
        graph = coo_matrix((np.ones(len(close)), close.T), shape=(len(v), len(v)))
        n, labels = connected_components(graph, directed=False)
        # Select an existing vertex most widely supported by incident faces; never average a roof edge.
        mass = np.linalg.norm(normal(v, f), axis=1)
        w = np.bincount(f.ravel(), weights=np.repeat(mass, 3), minlength=len(v))
        i = np.argsort(w, kind="stable")
        pick = np.zeros(n, int)
        np.maximum.at(pick, labels[i], np.arange(len(v)))
        p = v[i[pick]]
        need(np.max(np.linalg.norm(v - p[labels], axis=1)) < tol * 1.75, "oversized cluster")
        f = labels[f]
        v = p
    g = np.sort(f, axis=1)
    ok = (g[:, 1] != g[:, 0]) & (g[:, 1] != g[:, 2])
    f = f[ok]
    g = g[ok]
    _key, inv, count = np.unique(g, axis=0, return_inverse=True, return_counts=True)
    f = f[count[inv.reshape(-1)] == 1]
    return compact(v, f)


def surface(planes, wings, XY, labels=False):
    heights = XY[:, :2] @ planes[:, :2].T + planes[:, 2]
    clips = []
    if isinstance(wings, dict):
        clips = wings["clips"]
        wings = wings["lower"]
    a = np.column_stack([heights[:, w].min(1) for w in wings])
    if labels:
        z = a.argmax(1)
        lab = np.full(len(XY), -1, "i4")
        for j, w in enumerate(wings):
            m = z == j
            lab[m] = np.array(w)[heights[m][:, w].argmin(1)]
        val = a.max(1)
        for w in clips:
            high = heights[:, w].max(1)
            m = high < val
            lab[m] = np.array(w)[heights[m][:, w].argmax(1)]
            val = np.minimum(val, high)
        return lab
    val = a.max(1)
    for w in clips:
        val = np.minimum(val, heights[:, w].max(1))
    return val


def prepare_data(c, max_n=10000):
    X, N = c["X"], c["N"]
    i = np.flatnonzero(c["masks"]["roof"] & (abs(N[:, 2]) > 0.65))
    need(len(i) >= 48, "no supported planar sample")
    if len(i) > max_n:
        i = np.sort(np.random.default_rng(491).choice(i, max_n, replace=False))
    p = X[i]
    normal = N[i]
    normal = normal * np.sign(normal[:, 2:])
    return p, normal


def sample_planes(X, N, maxplanes=16):
    # Seeds from spatially distributed tangent neighborhoods. Sequential IRLS on the
    # selected inliers provides a measured SVD-independent plane per support.
    n = len(X)
    rng = np.random.default_rng(2345)
    center = X[:, :2].mean(0)
    A = np.c_[X[:, :2] - center, np.ones(n)]
    Z = X[:, 2]
    order = rng.permutation(n)
    seeds = order[: min(n, 1100)]
    _d, ix = cKDTree(X[:, :2]).query(X[seeds, :2], k=min(24, n), workers=1)
    a = A[ix]
    b = Z[ix]
    t = a.transpose(0, 2, 1)
    coef = np.linalg.solve(t @ a + np.eye(3) * 1.0e-8, t @ b[:, :, None])[:, :, 0]
    ok = np.median(abs((a * coef[:, None, :]).sum(2) - b), axis=1) < 0.14
    seed = coef[ok & (np.linalg.norm(coef[:, :2], axis=1) < 1.2)]
    need(len(seed), "no tangent seed")
    reps = order[: min(3000, n)]
    inlier = abs(A[reps] @ seed.T - Z[reps, None]) < 0.12
    sn = np.c_[-seed[:, :2], np.ones(len(seed))]
    sn /= np.linalg.norm(sn, axis=1, keepdims=True)
    inlier &= N[reps] @ sn.T > 0.935
    free = np.ones(n, bool)
    records = []
    threshold = max(13, int(n * 0.012))
    step = 0
    while len(records) < maxplanes and step < maxplanes * 3:
        step += 1
        ids = free[reps]
        if not ids.any():
            break
        count = inlier[ids].sum(0)
        j = count.argmax()
        if count[j] < max(5, threshold * len(reps) / n * 0.55):
            break
        p = seed[j]
        inlier[:, j] = False
        for tol in (0.22, 0.14, 0.115, 0.105):
            normal = np.r_[-p[:2], 1.0]
            normal /= np.linalg.norm(normal)
            chosen = free & (N @ normal > 0.925) & (abs(A @ p - Z) < tol)
            if chosen.sum() < threshold:
                break
            p = np.linalg.lstsq(A[chosen], Z[chosen], rcond=None)[0]
        if chosen.sum() < threshold:
            continue
        if np.linalg.norm(p[:2]) > 1.25:
            continue
        r = abs(A @ p - Z)
        inl = free & (r < 0.135) & (N @ normal > 0.935)
        if inl.sum() < threshold:
            continue
        if any(np.quantile(abs(A[inl] @ (p - q)), 0.75) < 0.1 for q, m in records):
            free[inl] = False
            continue
        records.append((p.copy(), int(inl.sum())))
        free[inl] = False
    need(records, "no planes")
    planes = np.asarray([r[0] for r in records])
    planes[:, 2] -= planes[:, :2] @ center
    return planes, [r[1] for r in records]


def learn(c):
    p, N = prepare_data(c)
    planes, support = sample_planes(p, N)
    H = p[:, :2] @ planes[:, :2].T + planes[:, 2]
    z = p[:, 2]
    near = np.argmin(abs(H - z[:, None]), axis=1)
    idx = np.flatnonzero(abs(H[np.arange(len(z)), near] - z) < 0.14)
    sets = H[idx] >= H[idx, near[idx], None] - 0.015
    sets, n = np.unique(sets, axis=0, return_counts=True)
    keep = [np.flatnonzero(s).tolist() for s, m in zip(sets, n) if m >= max(3, len(z) * 0.0008)]
    need(keep, "no consistent envelope")
    # Approximate a continuous piecewise planar field with very few clauses.
    values = np.column_stack([H[:, g].min(1) for g in keep])

    def penalty(d):
        return np.minimum(1.0, abs(d)) + 0.55 * np.minimum(0.85, np.maximum(d - 0.14, 0.0))

    y = np.full(len(z), z.min() - 1.0)
    clauses = []
    total = penalty(y - z).sum()
    for _ in range(min(18, len(keep))):
        test = np.maximum(y[:, None], values)
        loss = penalty(test - z[:, None]).sum(0)
        j = int(np.argmin(loss))
        if total - loss[j] < max(1.0, 0.0018 * len(z)):
            break
        clauses.append(keep[j])
        y = test[:, j]
        total = loss[j]
    need(clauses, "no explainable tiles")
    for i in range(len(clauses) - 1, -1, -1):
        subset = clauses[:i] + clauses[i + 1 :]
        if not subset:
            continue
        test = surface(planes, subset, p)
        loss = penalty(test - z).sum()
        if loss <= total + 0.0012 * len(z):
            y = test
            clauses = subset
            total = loss
    active = sorted({a for g in clauses for a in g})
    fitted = planes[active]
    clauses = [[active.index(k) for k in g] for g in clauses]
    spec = {
        "kind": "measured_envelope",
        "planes": fitted,
        "wings": clauses,
        "inlier_support": [support[j] for j in active],
        "n": len(z),
        "fit": robust_stats(abs(y - z)),
    }
    return spec


def refine(c, spec):
    X, _N = prepare_data(c)
    z = X[:, 2]
    planes = np.asarray(spec["planes"])
    wings = spec["wings"]
    H = X[:, :2] @ planes[:, :2].T + planes[:, 2]
    y = surface(planes, wings, X)
    low_idx = np.flatnonzero((y - z > 0.14) & (np.min(abs(H - z[:, None]), axis=1) < 0.16))
    need(len(low_idx) > 8, "no measured overrun")
    order = np.argmin(abs(H[low_idx] - z[low_idx, None]), axis=1)
    cover = H[low_idx] <= H[low_idx, order, None] + 0.015
    masks, n = np.unique(cover, axis=0, return_counts=True)
    variants = [np.flatnonzero(m).tolist() for m, nn in zip(masks, n) if nn >= 4]
    need(variants, "no measured clipping intersections")

    def cost(x):
        r = x - z[:, None]
        return np.minimum(1.0, abs(r)) + 0.95 * np.minimum(0.65, np.maximum(r - 0.16, 0.0))

    raw = np.column_stack([H[:, i].max(1) for i in variants])
    records = []
    err = cost(y[:, None]).sum()
    for q in range(min(len(variants), 10)):
        hit = np.minimum(raw, y[:, None])
        loss = cost(hit).sum(0)
        j = np.argmin(loss)
        if err - loss[j] < max(1.0, 0.00012 * len(y)):
            break
        records.append(variants[j])
        err = loss[j]
        y = hit[:, j]
    need(records, "no supported upper clipping")
    return dict(
        spec,
        kind=spec["kind"] + "_valleys",
        wings={"lower": wings, "clips": records},
        n_fit=len(X),
        fit=robust_stats(abs(y - z)),
    )


def partition(P, spec):
    planes = np.asarray(spec["planes"])
    wings = spec["wings"]
    bounds = np.array(P.bounds).reshape(2, 2)
    center = bounds.mean(0)
    radius = np.linalg.norm(np.ptp(bounds, axis=0))
    lines = [P.exterior, *list(P.interiors)]
    for i, a in enumerate(planes):
        for b in planes[:i]:
            n = a - b
            L = np.linalg.norm(n[:2])
            if L < 1.0e-8:
                continue
            n = n / L
            dist = center @ n[:2] + n[2]
            if abs(dist) > radius * 0.55:
                continue
            pt = center - dist * n[:2]
            direction = np.array([-n[1], n[0]]) * radius
            lines.append(sh.LineString([pt - direction, pt + direction]))
    Y = sh.node(sh.MultiLineString(lines))
    cells = sh.get_parts(sh.polygonize(sh.get_parts(Y)))
    centers = sh.point_on_surface(cells)
    i = sh.contains(P, centers) & (sh.area(cells) > 1.0e-10)
    xy = sh.get_coordinates(centers[i])
    labels = surface(planes, wings, xy, True)
    parts0 = [sh.union_all(cells[i][labels == j]) for j in np.unique(labels)]
    # Dissolve all hidden intersections before triangulation. A shared arc is simplified
    # once for both incident tiles; no independent vertex snapping.
    borders = sh.union_all([p.boundary for p in parts0])
    merged = sh.line_merge(borders)
    edges = sh.simplify(sh.get_parts(merged), 0.00008, preserve_topology=True)
    complete = sh.node(sh.MultiLineString(edges.tolist()))
    cells = sh.get_parts(sh.polygonize(sh.get_parts(complete)))
    cells = cells[sh.contains(P, sh.point_on_surface(cells)) & (sh.area(cells) > 1.0e-9)]
    need(
        abs(sum(p.area for p in cells) - P.area) < max(0.002, P.area * 0.00005),
        "roof partition coverage",
    )
    spec["panels"] = len(cells)

    def h(x):
        return surface(planes, wings, x)

    S = Shell()
    for j, polygon in enumerate(cells):
        S.face(sh.snap(polygon, P.exterior, 0.00025), h, j + 1)
    need(S.tris, "no triangulated lattice cells")
    v, f, _tag = S.make()
    v, f = collapse(v, f, 0.00023)
    need(len(f), "collapsed lattice panels")
    dx = normal(v, f)
    thin = dx[:, 2] <= 1.0e-10
    if thin.any():
        need(np.max(abs(dx[thin, 2])) < 0.00005, "folded profile")
        v, f = compact(v, f[~thin])
    need(len(f), "empty lattice lid")
    return v, f


def lower_wall(c, v, f):
    """Conform new panel seams to the registered wall without re-extruding a porch."""
    hull, ring, lower = c["lid"]
    vertices = np.asarray(v, float).copy()
    boundary = np.unique(edges(f))
    need(len(boundary) > 0, "closed roof supplied instead of open cap")
    xy = vertices[boundary, :2]
    original = np.asarray(hull.exterior.coords[:-1])
    distance, link = cKDTree(xy).query(original)
    need(
        np.max(distance) <= 0.00025 and len(np.unique(link)) == len(original),
        "missing measured eave knot",
    )
    line = hull.exterior
    offset = sh.distance(line, sh.points(xy))
    need(np.max(offset) <= 0.00025, "roof partition leaves registered eave")
    foot = sh.line_interpolate_point(line, sh.line_locate_point(line, sh.points(xy)))
    vertices[boundary, :2] = sh.get_coordinates(foot)
    vertices[boundary[link], :2] = original
    need((normal(vertices, f)[:, 2] > 0).all(), "folded roof after eave alignment")
    shell = Shell()
    shell.put(vertices[f], 1)
    datum = float(vertices[:, 2].min()) - (0.17 if len(boundary) > len(original) else 0.0)
    need(datum > c["q"]["v"][:, 2].min() + 0.45, "low roof conflicts with base")
    w, g = attach(c["q"], shell, hull, ring, lower)
    return w, g, datum


def synthesize(c, mode, compound=None):
    need(mode in MODES, "unknown lattice mode")
    hull = exposure(c)
    if mode.startswith("learn"):
        spec = c["envelope"].copy()
    else:
        need(compound and compound["kind"] == "compound_hip", "missing compound roof evidence")
        spec = {
            "kind": "measured_compound_hip",
            "planes": compound["planes"],
            "wings": compound["wings"],
            "source": "current training samples",
            "wing_support": compound["wing_support"],
            "plane_support": compound["plane_support"],
        }
    if mode.endswith("_valley"):
        spec = refine(c, spec)
    roof = partition(hull, spec)
    v, f, cut = lower_wall(c, *roof)
    spec.update(cut_z=cut, input_area=hull.area, lower_source="registered LoD1 wall and footing")
    return v, f, spec
