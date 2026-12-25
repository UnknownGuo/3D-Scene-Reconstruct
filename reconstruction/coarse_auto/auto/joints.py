"""Topology-preserving wall foundations, pitched top sheets and side-specific joins.
The native display ring is never inherited by the clean electromagnetic mesh.
"""

from collections import Counter
from functools import lru_cache

import checks as audit
import numpy as np
import shapely as sh
import trimesh as tm
from contact import collide, region
from scene import asf, data, dest, load
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon
from shapely.ops import split as split_polygon
from surface import area, delta, outer


def cdt(q):
    for v in sh.get_parts(sh.constrained_delaunay_triangles(q)):
        if v.area > 1.0e-9:
            yield np.array(sh.orient_polygons(v).exterior.coords)[:3]


def checks(V, F):
    mesh0 = tm.Trimesh(V, F, process=False)
    assert mesh0.is_watertight and mesh0.is_winding_consistent and mesh0.volume > 0, (
        mesh0.volume,
        mesh0.is_winding_consistent,
    )
    assert mesh0.area_faces.min() > 1.0e-10
    return dict(
        nv=len(V), nf=len(F), minface=mesh0.area_faces.min(), volume=mesh0.volume, watertight=True
    )


def volume(poly, low, high, m=None):
    # A common vertex map preserves the ridge. Cap and underside can both be sloped.
    p = sh.orient_polygons(poly)
    parts = [p]
    if m and m["kind"] == "gable":
        n = np.array(m["normal"])
        a = np.array(m["centre"]) + n * m["offset"]
        d = np.r_[-n[1], n[0]]
        parts = list(split_polygon(p, LineString([a - 800 * d, a + 800 * d])).geoms)
        assert len(parts) >= 2
    vertices = []
    faces = []
    idx = {}
    edges = {}

    def put(x):
        key0 = tuple(x.round(7))
        if key0 not in idx:
            lo, hi = low(x), high(x)
            assert hi > lo + 0.003, (hi, lo)
            idx[key0] = len(vertices)
            vertices.extend([[*x, hi], [*x, lo]])
        return idx[key0]

    for q in parts:
        for tri in cdt(q):
            a, b, c = [put(t) for t in tri]
            faces.extend([[a, b, c], [a + 1, c + 1, b + 1]])
            for i, j in [(a, b), (b, c), (c, a)]:
                tag = min(i, j), max(i, j)
                if tag in edges:
                    assert edges.pop(tag) == (j, i)
                else:
                    edges[tag] = (i, j)
    for i, j in edges.values():
        faces.extend([[j, i, i + 1], [j, i + 1, j + 1]])
    V = np.array(vertices, dtype="f")
    F = np.array(faces, dtype="i4")
    checks(V, F)
    return V, F


def fromtri(t):
    m = tm.Trimesh(
        vertices=np.asarray(t).reshape(-1, 3),
        faces=np.arange(np.size(t) // 3).reshape(-1, 3),
        process=True,
    )
    if not m.is_winding_consistent or m.volume < 0:
        m.fix_normals()
    V, F = np.asarray(m.vertices, dtype="f"), np.asarray(m.faces, dtype="i4")
    checks(V, F)
    return V, F


def bottom(v, f):
    low = v[:, 2].min()
    F = f[(v[f, 2] < low + 1.0e-6).all(1)]
    if len(F) == 0:
        return
    A = sh.union_all(sh.polygons(v[F, :2]))
    if A.geom_type != "Polygon" or not A.is_valid or len(A.interiors):
        return
    return A


def contour(e):
    link = {tuple(a): tuple(b) for a, b in e}
    assert len(link) == len(e) and set(link) == set(link.values()), "non manifold"
    start = x = next(iter(link))
    ring = []
    while x in link:
        ring.append(x)
        x = link.pop(x)
    assert x == start and not link, "disconnected ring"
    return np.array(ring, float)


def tangents(t, foot):
    # A non-interior vertex touching the exterior neighbour still splits its edge.
    # Preserve height by linear interpolation on that edge and fan to a strictly interior point.
    pieces = []
    R = np.array(foot.exterior.coords[:-1])
    for a, b in zip(t, np.roll(t, -1, axis=0)):
        d = b[:2] - a[:2]
        p = R - a[:2]
        u = p @ d / (d @ d)
        on = (
            (u > 1.0e-7)
            & (u < 1.0 - 1.0e-7)
            & (np.linalg.norm(p - u[:, None] * d, axis=1) < 1.0e-9)
        )
        pieces.append(a)
        for f in sorted(u[on]):
            pieces.append(a + (b - a) * f)
    if len(pieces) == 3:
        return [t]
    return [np.array([a, b, t.mean(0)]) for a, b in zip(pieces, np.roll(pieces, -1, axis=0))]


def normfp(fp):
    # Quantize ONLY an originally float-offset cell corner. Upper parts are held independently.
    u = np.array(fp.exterior.coords[:-1])
    near = np.rint(u * 2) * 0.5
    u = np.where(abs(near - u) < 0.000012, near, u)
    Y = sh.orient_polygons(Polygon(u))
    assert Y.is_valid and not Y.interiors
    return Y


def clip(t, fp):
    d = Polygon(t[:, :2]).difference(fp)
    if not d.area:
        return []
    if d.area < 2e-11:
        return []
    r = []
    for u in sh.get_parts(d):
        if u.area < 2e-11:
            continue
        for y in sh.get_parts(sh.constrained_delaunay_triangles(u)):
            if y.area < 2e-11:
                continue
            r.append(np.array(sh.orient_polygons(y).exterior.coords[:3]))
    if not r:
        return []
    R = np.stack(r)
    v = np.linalg.solve(np.c_[t[:, :2], np.ones(3)], t[:, 2])
    z = R @ v[:2] + v[2]
    return np.concatenate([R, z[:, :, None]], axis=2)


def footpatch(S, foot):
    idx = S.subset(foot.buffer(0.76).bounds)
    T = S.t[idx]
    pp = sh.polygons(T[:, :, :2])
    overlap = sh.area(sh.intersection(pp, foot))
    cs = overlap > 2.0e-11
    partial = cs & (overlap < area(T) - 2e-11)
    i = idx[cs]
    new = []
    ref = []
    additional = []
    for j in idx[partial]:
        m = clip(S.t[j], foot)
        if len(m):
            new.extend(m)
            ref.extend([j] * len(m))
    for j in idx[(~cs) & sh.intersects(pp, foot.boundary)]:
        m = tangents(S.t[j], foot)
        if len(m) > 1:
            new.extend(m)
            ref.extend([j] * len(m))
            additional.append(j)
    want = np.r_[i, np.array(additional, int)]
    P = np.asarray(new, float).reshape(-1, 3, 3)
    ref = np.array(ref, int)
    if len(P):
        # Weld intersections within floating precision of a pre-existing terrain vertex. Never change its height.
        g = np.concatenate([S.t[want].reshape(-1, 3), T[~cs].reshape(-1, 3)])
        D, J = cKDTree(g).query(P)
        P[D < 0.000019] = g[J[D < 0.000019]]
        P = asf(P)
        _, origin, back = np.unique(
            P[:, :, :2].reshape(-1, 2), axis=0, return_index=True, return_inverse=True
        )
        z = P.reshape(-1, 3)[origin[back.ravel()], 2].reshape(P[:, :, 2].shape)
        near = abs(z - P[:, :, 2]) < 0.000002
        P[:, :, 2] = np.where(near, z, P[:, :, 2])
        u = area(P)
        assert u.min() > -3.0e-9, ("negative", u.min())
        keep = u > 1.0e-11
        P = P[keep]
        ref = ref[keep]
        assert np.min(area(P)) > 1.0e-11
    U = np.concatenate([S.t[np.setdiff1d(idx, want)], P])
    a = outer(T)
    b = outer(U)
    assert b[1:] == (0, 0), ("nonmanifold", b[1:])
    add = delta(b[0], a[0])
    loss = delta(a[0], b[0])

    def calc(x):
        if not len(x):
            return np.empty(0)
        return np.max(
            sh.distance(
                sh.points(np.concatenate([x, x.mean(1)[:, None]], 1)[:, :, :2]), foot.exterior
            ),
            axis=1,
        )

    # Segments along an edge of the original domain are classified separately. Check for spurious cracks.
    leave = calc(add) > 0.000032
    if leave.any():
        assert len(loss) > 0, ("crack", int(leave.sum()), calc(add).max())
        lost_line = sh.multilinestrings(sh.linestrings(loss[:, :, :2]))
        assert sh.buffer(lost_line, 0.000032).covers(
            sh.multilinestrings(sh.linestrings(add[leave, :, :2]))
        ), ("unexpected seam", int(leave.sum()))
    if len(loss):
        old = sh.linestrings(loss[:, :, :2])
        assert np.all(sh.distance(foot, old) < 0.000032), ("lost seam", len(loss))
    exposed = b[0][calc(b[0]) <= 0.000032]
    # Only terrain nodes touching the true perimeter are candidates. Missing spans stay unpaired.
    pts = np.unique(exposed.reshape(-1, 3), axis=0).astype(float)
    assert len(pts) > 2, "no usable boundary"
    mid = sh.line_locate_point(foot.exterior, sh.points(pts[:, :2]))
    u = np.array(foot.exterior.coords[:-1])
    len(pts)
    d, j = cKDTree(pts[:, :2]).query(u)
    keep = d > 0.000027
    if keep.any():
        extras = u[keep]
        m = sh.line_locate_point(foot.exterior, sh.points(extras))
        # No terrain height is made here. Only the solid has a lower cap, with labelled unknown edge.
        zz = np.interp(m, mid, pts[:, 2], period=foot.length)
        pts = np.vstack([pts, np.c_[extras, zz]])
        mid = np.r_[mid, m]
    R = asf(pts[np.argsort(mid, kind="stable")])
    assert len(np.unique(R[:, :2], axis=0)) == len(R), "duplicate XY"
    ring = np.stack([R, np.roll(R, -1, axis=0)], 1).astype("f")
    miss = delta(ring, exposed)
    extra = delta(exposed, ring)
    assert len(extra) == 0, ("extra edges", len(extra))
    G = Polygon(R[:, :2])
    assert G.is_valid and G.boundary.hausdorff_distance(foot.boundary) < 0.000032, "damaged edge"
    assert abs(area(S.t[want]).sum() - area(P).sum() - overlap.sum()) < 0.001, "area balance"

    def length(x):
        return np.linalg.norm(x[:, 0, :2] - x[:, 1, :2], axis=1).sum()

    cert = dict(
        ground=area(S.t[want]).sum() - area(P).sum(),
        seam_m=length(exposed),
        gap_m=length(miss),
        perimeter=G.length,
        pairs=len(exposed),
        unpaired=len(miss),
        masked=np.bincount(S.src[idx], weights=overlap, minlength=5),
        ungrounded=foot.area - overlap.sum(),
        lost_boundary=len(loss),
        split_boundary=leave.sum(),
        change=G.symmetric_difference(foot).area,
        before=len(want),
        after=len(P),
        min_area=area(P).min() if len(P) else None,
    )
    return (want, P, ref, R, U, miss, exposed), cert


def floorcap(R):
    # Use original simple footprint triangles and split the boundary in 3D. Avoid long nearly collinear fans and folded slivers.
    G = Polygon(R[:, :2])
    assert sh.is_ccw(G.exterior)
    x = R[:, :2]
    n = len(R)
    z = sh.simplify(G, 0.000035, preserve_topology=True)
    w = np.array(sh.orient_polygons(z).exterior.coords[:-1])
    l = {tuple(v): i for i, v in enumerate(x)}
    small = [l[tuple(v)] for v in w]
    vlist = R.tolist()
    faces = []
    for t in cdt(z):
        j = [l[tuple(v)] for v in t]
        seg = []
        for a, b in zip(j, j[1:] + j[:1]):
            on = (b - a) % n
            ids = (a + np.arange(on)) % n
            use = (
                len(set(small) & set(ids)) == 1
                and sh.distance(LineString(x[[a, b]]), sh.points(x[ids])).max() < 0.00005
            )
            if use:
                seg.extend(list(ids))
            else:
                seg.append(a)
        if len(seg) == 3:
            faces.append(seg[::-1])
        else:
            u = len(vlist)
            vlist.append(R[j].mean(0).tolist())
            for a, b in zip(seg, seg[1:] + seg[:1]):
                faces.append([b, a, u])
    V = asf(vlist)
    F = np.array(faces, int)
    assert area(V[F]).max() < -1e-11, "cap fold"
    return V, F


def newwall(V, F, foot, R):
    # Preserve all upper faces and vertices in original order. Only the boundary chain changes.
    z = V[:, 2].min()
    low = V[:, 2] <= z + 1e-6
    high = np.flatnonzero(~low)
    d, j = cKDTree(R[:, :2]).query(V[low, :2])
    assert d.max() < 0.000035 and len(set(j)) == len(j), ("unpaired corner", d.max())
    coords, cap = floorcap(R)
    n = len(R)
    idx = np.zeros(len(V), int)
    idx[low] = j
    idx[~low] = np.arange(len(high)) + len(coords) + n
    assert V[high, 2].min() - R[:, 2].max() > 0.04, "no vertical separation"
    rim = R.copy()
    rim[:, 2] = 0.5 * (R[:, 2].max() + V[high, 2].min())
    first = len(coords)
    new = cap.tolist()
    verts = asf(np.vstack([coords, rim, V[high]]))
    for a in range(n):
        b = (a + 1) % n
        new.extend([[a, b, first + b], [a, first + b, first + a]])
    for g in F:
        m = low[g]
        l = m.sum()
        if l == 3:
            continue
        if l != 2:
            new.append((idx[g] + m.astype(int) * first).tolist())
            continue
        c, a, b = idx[np.roll(g, -np.flatnonzero(~m)[0])]
        chain = []
        for dr in (1, -1):
            items = (a + np.arange(((b - a) * dr) % n + 1) * dr) % n
            if len(set(j) & set(items)) != 2:
                continue
            err = sh.distance(LineString(R[[a, b], :2]), sh.points(R[items, :2])).max()
            if err < 0.000055:
                chain = list(items)
                break
        assert chain, "missing side"
        new.extend([[c, r + first, t + first] for r, t in zip(chain[:-1], chain[1:])])
    final = np.array(new, "i")
    q = checks(verts, final)
    assert np.array_equal(verts[len(coords) + n :], V[high])
    assert not len(outer(verts[final])[0])
    return verts, final, q


def roofnet(q):
    w, h = q["shape"]
    x = np.indices((h, w))[::-1].reshape(2, -1).T * q["step"] + q["lo"]
    # CCW: the same diagonal as used in the height evaluation.
    ij = np.arange(w * h).reshape(h, w)[:-1, :-1].flatten()
    f = (ij[:, None, None] + np.array([[0, 1, w + 1], [0, w + 1, w]])).reshape(-1, 3)
    return np.c_[x @ np.array(q["R"]).T, q["z"]][f]


def upper(T, P):
    a = sh.polygons(T[:, :, :2])
    inside = sh.covers(P, a)
    j = np.flatnonzero(sh.intersects(P, a) & ~inside)
    us = [x for x in T[inside]]
    for i in j:
        A = T[i]
        piece = sh.intersection(P, a[i])
        base = np.linalg.solve(np.c_[A[:, :2], np.ones(3)], A[:, 2])
        for x in sh.get_parts(piece):
            if x.area < 1e-10:
                continue
            for r in cdt(x):
                us.append(np.c_[r, np.c_[r, np.ones(3)] @ base])
    X = np.array(us).reshape(-1, 3)
    originals = T.reshape(-1, 3)
    dist, parent = cKDTree(originals[:, :2]).query(X[:, :2])
    near = dist < 0.000020
    X[near] = originals[parent[near]]
    v, ii, idx = np.unique(asf(X[:, :2]), axis=0, return_index=True, return_inverse=True)
    V = asf(X[ii])
    F = idx.reshape(-1, 3).astype("i")
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 0] != F[:, 2]) & (F[:, 1] != F[:, 2])]
    d = area(V[F])
    assert d.min() > 0, ("sliver", d.min())
    assert abs(P.area - d.sum()) < 0.0006, ("area difference", P.area - d.sum())
    e, n, b = outer(V[F])
    assert not n and not b
    R = contour(e)
    assert sh.is_ccw(Polygon(R[:, :2]).exterior)
    assert Polygon(R[:, :2]).boundary.hausdorff_distance(P.boundary) < 0.000034
    inverse = {tuple(v): i for i, v in enumerate(V)}
    return V, F, np.array([inverse[tuple(a)] for a in R])


def sheet(V, F, I):
    m = len(V)
    U = V.copy()
    U[:, 2] -= 0.06
    T = asf(np.vstack([V, U]))
    g = F.tolist() + (F[:, ::-1] + m).tolist()
    for a, b in zip(I, np.roll(I, -1)):
        g.extend([[b, a, m + a], [b, m + a, m + b]])
    g = np.array(g, "i")
    checks(T, g)
    return T, g


def necklace(x, fp):
    # For every original straight edge, split both rings at its exact corner and order independently.
    a = np.array(fp.exterior.coords[:-1])
    d, j = cKDTree(x[:, :2]).query(a)
    assert d.max() < 0.00004 and len(set(j)) == len(a), (
        "lost corner",
        d.max(),
        len(set(j)),
        len(j),
    )
    for u, v in zip(j, np.roll(j, -1)):
        yield (u + np.arange((v - u) % len(x) + 1)) % len(x)


def wallmesh(P, roof, R, clearance=0.00015):
    # Constant-height intermediate ring isolates lower changes from the top triangulation.
    P = sh.orient_polygons(P)
    V, F, I = roof
    V = V.copy()
    V[:, 2] -= 0.06 + clearance
    V = asf(V)
    Z = V[I, 2].min()
    assert Z > R[:, 2].max() + 0.01, ("ground above eaves", Z, R[:, 2].max())
    W, H = floorcap(R)
    m = len(V)
    n = len(R)
    mid = R.copy()
    mid[:, 2] = (Z + R[:, 2].max()) * 0.5
    v0 = asf(np.vstack([V, mid, W]))
    G = F.tolist() + (H + m + n).tolist()
    for a in range(n):
        b = (a + 1) % n
        G.extend([[m + n + a, m + n + b, m + b], [m + n + a, m + b, m + a]])
    topmid = V[I].copy()
    topmid[:, 2] = 0.72 * Z + 0.28 * R[:, 2].max()
    first = len(v0)
    v0 = asf(np.vstack([v0, topmid]))
    for a in range(len(I)):
        b = (a + 1) % len(I)
        G.extend([[first + a, first + b, I[b]], [first + a, I[b], I[a]]])
    for hi, lo in zip(necklace(V[I], P), necklace(R, P)):
        ix = first + hi
        iy = lo + m
        tx = np.linalg.norm(v0[ix, :2] - v0[ix[0], :2], axis=1)
        ty = np.linalg.norm(v0[iy, :2] - v0[iy[0], :2], axis=1)
        i = j = 0
        while i < len(ix) - 1 or j < len(iy) - 1:
            if i == len(ix) - 1 or (j + 1 < len(iy) and ty[j + 1] <= tx[i + 1]):
                G.append([iy[j], iy[j + 1], ix[i]])
                j += 1
            else:
                G.append([iy[j], ix[i + 1], ix[i]])
                i += 1
    F1 = np.array(G, "i")
    checks(v0, F1)
    assert not len(outer(v0[F1])[0])
    return v0, F1


def upward_faces(T):
    seen = area(T)
    return T[seen > 1.0e-10]


def roof_heights(T, X):
    # Independent triangle lookup at the original fixed points. No analytic predictions used here.
    a = sh.polygons(T[:, :, :2])
    tree = sh.STRtree(a)
    i, j = tree.query(sh.points(X[:, :2]), predicate="intersects")
    assert len(np.unique(i)) == len(X), ("missing roof samples", len(X) - len(np.unique(i)))
    A = T[j]
    bary = np.linalg.solve(
        np.concatenate([A[:, :, :2], np.ones((len(i), 3, 1))], 2).transpose(0, 2, 1),
        np.c_[X[i, :2], np.ones(len(i))][:, :, None],
    )[..., 0]
    y = np.full(len(X), np.nan)
    y[i] = (A[:, :, 2] * bary).sum(1)
    return y


@lru_cache(3)
def wallscreen(s):
    return load(dest(s) / "lowrise_screen.json"), np.load(dest(s) / "wall_samples.npz")["foot"]


def doubt(s, k, P):
    scr, ft = wallscreen(s)
    u = scr[k]
    guard = ft[u["start"] : u["end"]][np.array(u["screen"]) >= 2, :2]
    # Retain volume under ambiguous lower wall segments. Re-evaluate old guarded sections against the current polygon.
    if len(guard):
        guard = guard[sh.distance(sh.points(guard), P.exterior) < 0.27]
    return guard


def intmesh(t, p):
    d = Polygon(t[:, :2]).intersection(p)
    if not d.area or d.area < 2.0e-11:
        return []
    r = []
    for u in sh.get_parts(d):
        if u.area < 2.0e-11:
            continue
        for y in sh.get_parts(sh.constrained_delaunay_triangles(u)):
            if y.area < 2.0e-11:
                continue
            r.append(np.array(sh.orient_polygons(y).exterior.coords[:3]))
    if not r:
        return []
    R = np.stack(r)
    z = np.linalg.solve(np.c_[t[:, :2], np.ones(3)], t[:, 2])
    return np.concatenate([R, (R @ z[:2] + z[2])[:, :, None]], axis=2)


def length(e):
    return np.linalg.norm(e[:, 0, :2] - e[:, 1, :2], axis=1).sum()


def divided(fn, ring, base):
    # Intersection line belongs to the vertical wall. Retain the old lower envelope everywhere the
    # terrain sits higher. Where terrain is lower, limit extension exactly as in the first proposal.
    z = ring[:, 2] - base
    floor = ring.copy()
    floor[z > 0.00002, 2] = base
    floor = asf(floor)
    assert np.max(abs(floor[:, 2] - base)) < 0.85002
    V, F = fn(ring)
    if np.array_equal(ring, floor):
        return V, F
    # Locate the cap by actual coordinates, keep the previous top & side vertices.
    a, b = floorcap(ring)
    v, f = floorcap(floor)
    assert np.array_equal(f, b)
    d, idx = cKDTree(V).query(a)
    assert d.max() < 0.000001 and len(set(idx)) == len(idx)
    mask = np.isin(F, idx).all(1)
    assert mask.sum() == len(f) and np.array_equal(F[mask], idx[b])
    out = F[~mask].tolist()
    n = len(ring)
    extra = np.flatnonzero((v != a).any(1))
    remap = idx.copy()
    remap[extra] = np.arange(len(extra)) + len(V)
    W = np.vstack([V, v[extra]])
    out.extend(remap[f].tolist())
    for j in range(n):
        h = (j + 1) % n
        A, B = remap[[j, h]]
        C, D = idx[[h, j]]
        if B != C:
            out.append([A, B, C])
        if D != A:
            out.append([A, C, D])
    out = np.array(out, "i")
    used, mapping = np.unique(out, return_inverse=True)
    W = W[used]
    out = mapping.reshape(-1, 3).astype("i")
    checks(W, out)
    assert not len(outer(W[out])[0])
    return W, out


def surface_patch(S, s, k, P, base, keep_all=False):
    screen = doubt(s, k, P)
    fp = normfp(P)
    (ix, new, ref, R, U, miss, exposed), cert = footpatch(S, fp)
    backup = R.copy()
    verts = R[:, :2]
    variation = abs(R[:, 2] - base)
    high = variation > 0.85
    conflict = cKDTree(screen).query(verts)[0] < 0.52 if len(screen) else np.zeros(len(R), bool)
    # The original base is kept on either side of an uncertified section. No neighbouring contour is extrapolated into a hole.
    missing = ~np.isin(
        np.ascontiguousarray(R, "f").view("V12").ravel(),
        np.ascontiguousarray(exposed.reshape(-1, 3), "f").view("V12").ravel(),
    )
    unsafe = (R[:, 2] < base - 0.85) | conflict | missing
    bend = np.zeros(len(R), bool)
    if unsafe.any():
        # A short unmodified strip prevents a vertical jump on the retained wall.
        bend = cKDTree(R[unsafe, :2]).query(verts)[0] < 0.34
        unsafe |= bend
    R = R.copy()
    R[unsafe & (R[:, 2] < base), 2] = base
    R = asf(R)
    assert min(R[:, 2] - base) > -0.85002
    # Interior clipping removes only preview material. Preserve every observed/inferred/vegetation surface
    # and retain a collar at ambiguous high or through-ray sections.
    T = S.t[ix]
    owner = S.src[ix]
    ret = (owner != 4) | S.ok[ix] | (S.D[ix] != 0)
    if unsafe.any():
        ret |= cKDTree(R[unsafe, :2]).query(T[:, :, :2])[0].min(1) < 0.53
    if np.min(backup[:, 2] - base) < -0.85:
        # Keep ground under a recessed or unusually low opening. A removed floor must be hidden by a solid.
        backup[backup[:, 2] < base - 0.85, :2]
        ret[:] = True  # Never excavate below a visible unsupported section.
    if len(screen):
        ret |= cKDTree(screen).query(T[:, :, :2])[0].min(1) < 0.8
    # The footprint of a competing interpretation stays entirely reversible.
    if keep_all:
        ret[:] = True
    refmap = Counter(ref)
    inter = []
    extra = []
    for i in ix[ret]:
        if not refmap[i]:
            inter.append(S.t[i])
            extra.append(i)
            continue
        piece = intmesh(S.t[i], fp)
        if len(piece):
            inter.extend(piece)
            extra.extend([i] * len(piece))
    if inter:
        inter = asf(inter)
        extra = np.array(extra, int)
        fixed = np.concatenate([S.t[ix].reshape(-1, 3), new.reshape(-1, 3)])
        dist, j = cKDTree(fixed).query(inter)
        inter[dist < 0.000021] = fixed[j[dist < 0.000021]]
        keep = area(inter) > 1.0e-11
        inter = inter[keep]
        extra = extra[keep]
        new = np.concatenate([new, inter])
        ref = np.r_[ref, extra]
        U = np.concatenate([U, inter])
    # True post-join topology. Only edges inside the occluded footprint may be masked.
    idx = S.subset(fp.buffer(0.76).bounds)
    a = outer(S.t[idx])
    b = outer(U)
    assert a[1:] == b[1:] == (0, 0), ("nonmanifold", b[1:])
    plus = delta(b[0], a[0])
    minus = delta(a[0], b[0])
    if keep_all:
        assert not len(plus) and not len(minus), "new boundary on reversible patch"
    else:
        assert len(plus)
    for label, L in [("lost", minus), ("new", plus)]:
        if not len(L):
            continue
        bad = ~sh.covers(fp.buffer(0.00004), sh.linestrings(L[:, :, :2]))
        if bad.any() and label == "new":
            assert len(minus) and sh.buffer(
                sh.multilinestrings(sh.linestrings(minus[:, :, :2])), 0.00004
            ).covers(sh.multilinestrings(sh.linestrings(L[bad, :, :2]))), ("orphan", len(L[bad]))
        elif bad.any():
            assert np.max(sh.distance(fp, sh.linestrings(L[bad, :, :2]))) < 0.00004, (
                "lost unrelated edge"
            )
    before = np.bincount(owner, weights=area(T), minlength=5)
    after = np.bincount(S.src[ref], weights=area(new), minlength=5)
    assert max(abs(before[:4] - after[:4])) < 0.00008 and after[4] < before[4] + 0.00002, (
        "lost source",
        before - after,
    )
    # Each measurable piece must be a subdivision, conserving every original triangle individually.
    total = np.bincount(ref, weights=area(new), minlength=len(S.t))[ix]
    assert (abs(total[ret] - area(T)[ret]) < 0.000032).all(), "lost parent"
    boundary = np.stack([R, np.roll(R, -1, axis=0)], axis=1).astype("f")
    unpaired = delta(boundary, b[0])
    eq = delta(boundary, unpaired)
    # A retained observed inner triangle could still pass the wall. Count actual incident pairs separately.
    cert.update(
        old_material=before,
        new_material=after,
        hidden=before - after,
        exposed_m=length(eq),
        exposed_n=len(eq),
        unpaired_m=length(unpaired),
        unpaired_n=len(unpaired),
        high=int(high.sum()),
        conflict=int(conflict.sum()),
        doubt=screen,
        move=max(np.maximum(base - R[:, 2], 0)),
        insert_above=max(np.maximum(R[:, 2] - base, 0)),
        previous=max(variation),
        above85=length(boundary[high | np.roll(high, -1)]),
        base=base,
        gap_edge=miss,
        retained_area=float(
            np.sum(area(new)) - cert.get("min_area", 0) if cert.get("min_area") is not None else 0
        ),
        loss=len(minus),
        add=len(plus),
        new_topological_area=area(new).sum(),
    )
    cert.pop("retained_area", None)
    assert cert["exposed_m"] <= cert["perimeter"] + 0.0003
    return (
        dict(
            t=new,
            index=ix,
            refs=ref,
            ring=R,
            matched=eq,
            unpaired=unpaired,
            original_heights=backup,
        ),
        U,
        cert,
    )


def meshall(G):
    return np.vstack([v[f] for v, f in G.values()])


def ring_edges(r):
    return np.stack([r, np.roll(r, -1, axis=0)], axis=1).astype("f")


def segmentid(X):
    a = X.copy()
    a[a == 0] = 0.0
    z = a.reshape(-1, 2, 3)
    m = (
        (z[:, 0, 0] > z[:, 1, 0])
        | ((z[:, 0, 0] == z[:, 1, 0]) & (z[:, 0, 1] > z[:, 1, 1]))
        | ((z[:, 0, 0] == z[:, 1, 0]) & (z[:, 0, 1] == z[:, 1, 1]) & (z[:, 0, 2] > z[:, 1, 2]))
    )
    z[m] = z[m, ::-1]
    return np.ascontiguousarray(z.reshape(-1, 6).astype("<f")).view("V24").ravel()


def joinstats(G, S, R):
    T = meshall(G)
    ix = region(S, T)
    B = S.t[ix]
    vv = segmentid(ring_edges(R))

    def match(Z):
        return np.isin(vv, segmentid(Z[:, [[0, 1], [1, 2], [2, 0]]]))

    Bids = np.repeat(ix, 3)
    allids = segmentid(B[:, [[0, 1], [1, 2], [2, 0]]])
    np.zeros(len(vv), "i")
    exact = match(T) & match(B)
    assert match(T).all(), "planned wall edge absent"
    cid = np.full(len(vv), 0, "i")
    for cls in [4, 3, 2, 1]:
        m = S.src[Bids] == cls
        cid[np.isin(vv, allids[m])] = cls
    unique, n = np.unique(allids, return_counts=True)
    free = np.isin(vv, unique[n == 1]) & exact
    L = np.linalg.norm(np.diff(R[np.r_[np.arange(len(R)), 0], :2], axis=0), axis=1)
    return dict(
        perimeter=L.sum(),
        matched=L[exact].sum(),
        incidences=int(exact.sum()),
        segments=len(vv),
        closed=bool(exact.all()),
        boundary=L[free].sum(),
        outer_edges=free.sum(),
        behind=L[exact & ~free].sum(),
        unmatched=L[~exact].sum(),
        levels=np.bincount(cid, weights=L, minlength=5),
        raw=cid,
    )


def reindex_cells(a):
    ia = np.argsort(a["cell"], kind="stable")
    assert len(ia) == len(a["tri"])
    for name in a:
        if name in FACE_META:
            a[name] = a[name][ia]
    a["offset"] = np.r_[0, np.cumsum(np.bincount(a["cell"], minlength=np.prod(a["shape"])))]
    return a


def alter(base, i, t, j, stage):
    n = len(base["cell"])
    assert len(np.unique(i)) == len(i)
    assert len(j) == len(t)
    assert not len(j) or np.isin(j, i).all()
    keep = np.ones(n, bool)
    keep[i] = False
    result = {**base}
    for k, x in base.items():
        if k in FACE_META:
            val = (
                t.astype(x.dtype)
                if k == "tri"
                else np.full(len(j), stage, x.dtype)
                if k == "revision"
                else x[j]
            )
            result[k] = np.concatenate([x[keep], val])
    return reindex_cells(result)


FACE_META = (
    "tri",
    "source",
    "allowed",
    "cell",
    "original",
    "side",
    "method",
    "material",
    "revision",
    "parent_face",
)


def actual(S, s, k, G, patch=None):
    T = meshall(G)
    i = region(S, T)
    if patch is not None:
        i = np.setdiff1d(i, patch["index"])
        J = np.r_[i, patch["refs"]]
        M = np.concatenate([S.t[i], patch["t"]])
    else:
        J = i
        M = S.t[i]
    a, b, v, w = audit.intersect(T, M)
    c = S.c[J[b]]
    D = data(s)[4]["road_direct"].ravel()[c]
    C = np.unique(c[D])
    return dict(
        pairs=len(a),
        cells=len(set(c)),
        direct=len(C),
        road=C,
        road_pairs=int(D.sum()),
        categories=Counter(S.src[J[b]].tolist()),
        length=float(np.linalg.norm(w - v, axis=1).sum()),
        risers=collide(T, S.wall) if len(S.wall) else 0,
    )
