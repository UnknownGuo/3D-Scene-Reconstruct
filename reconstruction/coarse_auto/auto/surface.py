"""Explicit CCW face stream with variable face counts per cell and provenance. No legacy reader edits."""

import warnings
from pathlib import Path

import numpy as np
import shapely as sh
from scene import asf, dest, dump, home, site, terrain, xy
from shapely.geometry import Polygon
from support import survey

VERSION = "coarse-auto/1"


def assign_corners(h, src, changed):
    # Priority follows evidence. Never obtain an observed corner from an inferred, vegetation or placeholder neighbour.
    H, W = h.shape

    def fan(x, v):
        f = np.pad(x, 1, constant_values=v)
        return np.stack([f[:-1, :-1], f[:-1, 1:], f[1:, :-1], f[1:, 1:]], -1)

    Z = fan(h, np.nan)
    r = fan(src, 0)
    rank = np.where(r > 0, r, 5)
    sel = rank == rank.min(-1, keepdims=True)
    x = np.where(sel, Z, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        z = np.nanmedian(x, -1)
    return z, fan(changed, False).any(-1)


def lift(T, cell, template):
    # Reuse the parent XY topology wherever possible. At new cells preserve the actual solved centre.
    src, h, ch = (template[k] for k in ("src", "h", "changed"))
    H, W = src.shape
    Z, active = assign_corners(h, src, ch)
    ij = np.rint(T[..., :2] * 2).astype("i")
    i, j = ij[..., 0], ij[..., 1]
    # Rebuilt neighbours may have *other* corners outside the affected zone. At those exact
    # coordinates keep the authored parent corner, including the old diagonal height convention.
    m = active[j, i]
    Z[j[~m], i[~m]] = T[..., 2][~m]
    T[..., 2] = np.where(m, Z[j, i], T[..., 2])
    adaptive = np.zeros_like(ch)
    if np.any(ch):
        # Constrain mixed vertices by two or more neighbours of the same local plane. Do not borrow a
        # leaf/vehicle-height corner. Preserve the conflicting centre as its own vertex; real steps use
        # measured breaklines below. This only changes the 0.5 m support footprint, never a source height.
        def fan(x, v):
            f = np.pad(x, 1, constant_values=v)
            return np.stack([f[:-1, :-1], f[:-1, 1:], f[1:, :-1], f[1:, 1:]], -1)

        hz = fan(h, np.nan)
        eligible = fan(
            (template["method"] == 1)
            | (template["method"] == 2)
            | (template["method"] == 4)
            | (template["method"] == 6),
            False,
        )
        high = fan((src == 1) | (src == 3) | (src == 4), False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            prior = np.nanmedian(np.where(eligible, hz, np.nan), -1)
            span = np.nanmax(np.where(eligible, hz, np.nan), -1) - np.nanmin(
                np.where(eligible, hz, np.nan), -1
            )
        # No supported neighbour borrows a placeholder elevation. Re-test from the derived vertex support tier.
        support = fan((src == 1) | (src == 2), False)
        agree = abs(hz - prior[..., None]) < 0.115
        backed = (agree & support).any(-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            exact = np.nanmedian(np.where(agree & support, hz, np.nan), -1)
        target = np.where(backed, exact, prior)
        adopt = (
            (eligible.sum(-1) >= 2)
            & (span < 0.13)
            & (abs(Z - prior) > 0.16)
            & (np.sum((abs(hz - prior[..., None]) > 0.16) & high, axis=-1) <= 2)
        )
        # Keep vertex assignments evidentially pure: if an observation abuts a speculative corner it
        # gets its own matching central sample and a flagged transition on the affected triangle pair.
        adaptive = (adopt[:-1, :-1] | adopt[:-1, 1:] | adopt[1:, :-1] | adopt[1:, 1:]) & (src > 0)
        Z[adopt] = target[adopt]
        m2 = adopt[j, i]
        T[..., 2] = np.where(m2, Z[j, i], T[..., 2])
    else:
        adopt = np.zeros_like(active)
    T = T.astype("f").astype(float)
    rebuild = ch | adaptive
    I = np.flatnonzero(rebuild.ravel())
    x, y = xy(I, W).T
    X = np.stack([x, y, h.ravel()[I]], -1)
    cornerX = X[:, None, :2] + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.25
    u, v = np.moveaxis((cornerX * 2).astype(int), -1, 0)
    V = np.concatenate([cornerX, Z[v, u, None]], -1)
    # Four triangle fan. If the centre is a controlled point it survives export exactly.
    F = np.stack([V, np.roll(V, -1, axis=1), np.broadcast_to(X[:, None], V.shape)], 2).reshape(
        -1, 3, 3
    )
    keep = ~rebuild.ravel()[cell]
    new = np.concatenate([T[keep], F])
    C = np.r_[cell[keep], np.repeat(I, 4)]
    return new, C, adopt, adaptive


def split_line(t, o, n, d):
    p = (t[:, :2] - o) @ n - d
    if p.min() >= -1.0e-8:
        return [(1, t)]
    if p.max() <= 1.0e-8:
        return [(-1, t)]
    out = []
    for sign in [-1, 1]:
        v = []
        for i, q in enumerate(t):
            if p[i - 1] * p[i] < 0 and min(abs(p[i - 1]), abs(p[i])) > 1.0e-8:
                a = t[i - 1] + (q - t[i - 1]) * (p[i - 1] / (p[i - 1] - p[i]))
                v.append(a)
            if sign * p[i] >= -1.0e-8:
                v.append(q)
        for j in range(1, len(v) - 1):
            out.append((sign, np.array([v[0], v[j], v[j + 1]])))
    return out


def curb_pieces(a, o, n, u, d, lo, hi):
    # A split can stop only on a vertex. At each end, taper the break to zero and connect the final
    # cut edge to the opposite original corner. Never leave an extra vertex on an unsplit edge.
    ps = (a[:, :2] - o) @ n - d
    h = []
    for i in range(3):
        j = (i + 1) % 3
        if ps[i] * ps[j] < 0 and min(abs(ps[i]), abs(ps[j])) > 1.0e-8:
            x = a[i] + (a[j] - a[i]) * (ps[i] / (ps[i] - ps[j]))
            if lo - 1.575 <= (x[:2] - o) @ u <= hi + 1.575:
                h.append((i, j, x))
    if len(h) == 2 or (abs(ps) < 1.0e-8).any():
        return split_line(a, o, n, d)
    if not h:
        return [(1 if ps.mean() > 0 else -1, a)]
    i, j, x = h[0]
    k = 3 - i - j
    assert ((a[:, :2] - o) @ u).max() <= lo - 0.84 or ((a[:, :2] - o) @ u).min() >= hi + 0.84
    return [
        (1 if ps[i] > 0 else -1, np.array([a[i], x, a[k]])),
        (1 if ps[j] > 0 else -1, np.array([x, a[j], a[k]])),
    ]


def curb_overlay(T, C, S, U, D, r):
    # Taper only along and away from a measured step. The two sides have disjoint breakline vertices.
    o, u, n = [np.array(r[k]) for k in ["origin", "u", "n"]]
    z = r["evidence"]
    d = z["cut"]
    lo = r["lo"]
    hi = r["hi"]
    xy0 = T[:, :, :2] - o
    t = xy0 @ u
    v = xy0 @ n - d
    active = (t.max(1) > lo - 1.6) & (t.min(1) < hi + 1.6) & (v.min(1) < 1.5) & (v.max(1) > -1.5)
    rows = []
    states = []
    sides = []
    wall = []

    def adjust(t, side):
        l = (t[:, :2] - o) @ u
        w = (t[:, :2] - o) @ n - d
        # Fade before leaving the supported strip. Preserve the marked side of the terrain.
        c = np.clip(1 - np.maximum(lo - l, l - hi) / 0.84, 0, 1) * np.clip(
            1 - (np.abs(w) - 0.24) / 0.48, 0, 1
        )
        z0 = np.polyval(z["fits"][int(side > 0)], l)
        a = t.copy()
        a[:, 2] += c * (z0 - a[:, 2])
        return a, c

    for i in np.flatnonzero(active):
        a = T[i]
        for sign, f in curb_pieces(a, o, n, u, d, lo, hi):
            B, weight = adjust(f, sign)
            rows.append(B)
            states.append(i)
            sides.append(sign if weight.max() > 0.000001 else 0)
            if sign != -1:
                continue
            mask = abs((B[:, :2] - o) @ n - d) < 1.0e-7
            if mask.sum() == 2:
                edge = f[mask]
                b = adjust(edge, -1)[0]
                a0 = adjust(edge, 1)[0]
                if (b[1, :2] - b[0, :2]) @ u < 0:
                    b = b[::-1]
                    a0 = a0[::-1]
                for t0 in [[b[0], b[1], a0[0]], [a0[0], b[1], a0[1]]]:
                    tri = np.array(t0)
                    if np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])) > 1e-7:
                        wall.append(tri)
    if not rows:
        return T, C, S, U, D, []
    states = np.array(states)
    sides = np.array(sides, dtype="i1")
    fidx = np.r_[np.where(~active)[0], states]
    C = C[fidx]
    S = S[fidx].copy()
    U = U[fidx].copy()
    D = np.r_[D[~active], sides]
    # All newly modelled kerb surfaces are inferences. Prior labels are retained separately.
    change = D != 0
    S[change & (S == 1)] = 2
    U[change] = False
    return np.concatenate([T[~active], np.array(rows)]), C, S, U, D, wall


def outside(t, p):
    q = Polygon(t[:, :2])
    if not p.intersects(q) or p.intersection(q).area < 1e-10:
        return [t]
    z = np.linalg.solve(np.c_[t[:, :2], np.ones(3)], t[:, 2])
    res = []
    for m in sh.get_parts(q.difference(p)):
        if m.area < 1.0e-9:
            continue
        for a in sh.get_parts(sh.constrained_delaunay_triangles(m)):
            if a.area < 1.0e-9:
                continue
            v = np.asarray(sh.orient_polygons(a).exterior.coords)[:3]
            res.append(np.c_[v, np.c_[v, np.ones(3)] @ z])
    return res


def cut_at(T, C, S, U, D, shapes):
    if not shapes:
        return T, C, S, U, D, 0.0
    p = sh.union_all(shapes)
    x, y, X, Y = p.bounds
    sel = (
        (T[:, :, 0].max(1) > x)
        & (T[:, :, 0].min(1) < X)
        & (T[:, :, 1].max(1) > y)
        & (T[:, :, 1].min(1) < Y)
    )
    out = []
    indices = []
    loss = 0.0
    for i in np.flatnonzero(sel):
        t = T[i]
        part = outside(t, p)
        out.extend(part)
        indices.extend([i] * len(part))
        loss += Polygon(t[:, :2]).area - sum(Polygon(q[:, :2]).area for q in part)
    idx = np.r_[np.where(~sel)[0], np.array(indices, int)]
    return (
        np.concatenate([T[~sel], np.array(out).reshape(-1, 3, 3)]),
        C[idx],
        S[idx],
        U[idx],
        D[idx],
        loss,
    )


def area(T):
    return 0.5 * np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])[:, 2]


def centre_islands(T, C, S, U, D, transition, guarded, adaptive):
    # Preserve four rays from each unchanged sample to a quarter-cell core. Changed boundary strips
    # around a height disagreement are fully detachable. They cannot certify an observed sample.
    i = np.flatnonzero(adaptive.ravel()[C] & np.isin(S, [1, 3]))
    assert len(i) % 4 == 0
    if len(i) == 0:
        return T, C, S, U, D
    a, b, x = T[i].transpose(1, 0, 2)
    u = (a + x) / 2
    v = (b + x) / 2
    u[:, 2] = x[:, 2] + np.clip(u[:, 2] - x[:, 2], -0.025, 0.025)
    v[:, 2] = x[:, 2] + np.clip(v[:, 2] - x[:, 2], -0.025, 0.025)
    core = np.stack([u, v, x], 1)
    t1 = np.stack([a, b, u], 1)
    t2 = np.stack([u, b, v], 1)
    mid = transition[i]
    T[i] = core
    newS = S[i].copy()
    newS[mid] = 4
    newU = U[i].copy()
    newU[mid] = False
    assert np.allclose(x[:, :2], xy(C[i], int(adaptive.shape[1])))
    return (
        np.concatenate([T, t1, t2]),
        np.r_[C, C[i], C[i]],
        np.r_[S, newS, newS],
        np.r_[U, newU, newU],
        np.r_[D, D[i], D[i]],
    )


def build(s, directory=None):
    output = dest(s) if directory is None else Path(directory)
    assert output.resolve().is_relative_to(home)
    a = dict(np.load(output / "terrain_input.npz"))
    src = a["src"]
    H, W = src.shape
    ids = np.flatnonzero(src > 0)
    T = terrain(s)[ids].reshape(-1, 3, 3)
    C = np.repeat(ids, 2)
    T, C, guarded, adaptive = lift(T, C, a)
    S = src.ravel()[C]
    U = a["support"].ravel()[C]
    D = np.zeros(len(S), "i1")
    walls = []
    # Explicit edge apron on the high side of a mixed vertex. It must be switchable and cannot grant contact.
    zhigh = a["h"].ravel()[C]
    ii = np.rint(T[:, :, :2] * 2).astype(int)
    iscorner = (abs(T[:, :, :2] * 2 - ii) < 1e-6).all(2)
    transition = (
        iscorner & guarded[ii[:, :, 1], ii[:, :, 0]] & (abs(T[:, :, 2] - zhigh[:, None]) > 0.15)
    ).any(1)
    T, C, S, U, D = centre_islands(T, C, S, U, D, transition, guarded, adaptive)
    shift = adaptive.ravel()[C]
    U[shift & ~np.isin(S, [1, 2])] = False
    print(
        "corner guard",
        s,
        guarded.sum(),
        "faces",
        transition.sum(),
        "centres preserved",
        adaptive.sum(),
        flush=True,
    )
    for e in survey(s)["steps"]:
        # Keep previous cuts intact. Roll back a proposal that creates a sliver or loses source area.
        try:
            TT, CC, SS, UU, DD, wall = curb_overlay(T, C, S, U, D, e)
            if not wall or np.min(area(asf(TT))) <= 1.0e-10:
                raise ValueError("degenerate or missing riser")
            assert abs(area(asf(TT)).sum() - area(T).sum()) < 0.00015
            T, C, S, U, D = TT, CC, SS, UU, DD
            walls.extend(wall)
            e["accepted"] = True
        except (AssertionError, ValueError) as exc:
            e.update(accepted=False, rejected=str(exc) or "precision")
    dump("split_decisions.json", survey(s))
    loss = 0.0
    idx = np.argsort(C, kind="stable")
    T = T[idx].astype("f")
    C = C[idx].astype("i4")
    S = S[idx]
    U = U[idx]
    D = D[idx]
    chunk = np.bincount(C, minlength=H * W)
    walls = np.array(walls, dtype="f").reshape(-1, 3, 3)
    F = dict(
        version=VERSION,
        unit="m",
        role="development_only",
        shape=[H, W],
        guarded=guarded,
        adaptive=adaptive,
        cell=C,
        offset=np.r_[0, np.cumsum(chunk)].astype("i4"),
        tri=T,
        source=S,
        allowed=U,
        original=a["original"].ravel()[C],
        material=a["cls"].ravel()[C],
        side=D,
        method=a["method"].ravel()[C],
        risers=walls,
    )
    area0 = area(T.astype(float))
    assert np.isfinite(T).all() and np.all(area0 > 0), (area0.min(), T[area0.argmin()])
    assert abs(area0.sum() + loss - 0.25 * len(ids)) < 0.0005
    np.savez_compressed(output / "surface_faces.npz", **F)
    print(
        s,
        len(T),
        "faces, max",
        chunk.max(),
        "risers",
        len(walls),
        "cut",
        loss,
        "area",
        area0.sum(),
        flush=True,
    )
    dump(
        output / "face_stats.json",
        dict(
            version=VERSION,
            faces=len(T),
            cut=loss,
            risers=len(walls),
            area=area0.sum(),
            n_by_src=np.bincount(S, minlength=5),
            cells_by_count=np.bincount(chunk),
            changed=int(a["changed"].sum()),
        ),
    )


def outer(T):
    t = np.ascontiguousarray(T.astype("<f4").reshape(-1, 3))
    t[t == 0] = 0.0
    # Raw float32 coordinate keys. No rounding over a crack.
    p = t.view("V12").ravel()
    uniq, j, inv = np.unique(p, return_index=True, return_inverse=True)
    ix = inv.reshape(-1, 3).astype(np.int64)
    n = len(j)
    a = ix.flatten()
    b = np.roll(ix, -1, axis=1).flatten()
    assert (a != b).all()
    z = np.minimum(a, b) * n + np.maximum(a, b)
    _, q, g, count = np.unique(z, return_index=True, return_inverse=True, return_counts=True)
    c = np.bincount(g.ravel(), weights=np.where(a < b, 1, -1))
    m = count == 1
    return (
        t[j][np.c_[a[q[m]], b[q[m]]]],
        int(np.sum(count > 2)),
        int(np.sum((count == 2) & (abs(c) > 0))),
    )


def delta(x, y):
    def lines(x):
        z = x.copy()
        b = (
            (z[:, 0, 0] > z[:, 1, 0])
            | ((z[:, 0, 0] == z[:, 1, 0]) & (z[:, 0, 1] > z[:, 1, 1]))
            | ((z[:, 0, 0] == z[:, 1, 0]) & (z[:, 0, 1] == z[:, 1, 1]) & (z[:, 0, 2] > z[:, 1, 2]))
        )
        z[b] = z[b, ::-1]
        return np.ascontiguousarray(z.reshape(-1, 6)).view("V24").ravel()

    return x[~np.isin(lines(x), lines(y))]


class Surface:
    def __init__(self, s, path=None, F=None):
        self.s = s
        if F is None:
            F = dict(np.load(path or dest(s) / "surface_faces.npz"))
        assert (
            str(F["version"]) == VERSION
            and str(F["unit"]) == "m"
            and str(F["role"]) == "development_only"
        )
        self.shape = tuple(F["shape"])
        self.W = self.shape[1]
        self.t = F["tri"].astype(float)
        self.c = F["cell"]
        self.off = F["offset"]
        self.src = F["source"]
        self.ok = F["allowed"]
        self.wall = F["risers"].astype(float)
        self.D = F["side"]
        assert np.array_equal(np.repeat(np.arange(len(self.off) - 1), np.diff(self.off)), self.c)
        assert (
            len(self.c) == len(self.t) == len(self.ok) == len(self.src)
            and self.off[0] == 0
            and self.off[-1] == len(self.t)
        )
        assert (
            np.all(area(self.t) > 0)
            and np.isfinite(self.t).all()
            and not np.any(self.ok & ~np.isin(self.src, [1, 2]))
        )

    def subset(self, bounds):
        x, y, X, Y = bounds
        H, W = self.shape
        ys = np.arange(
            max(0, int(np.floor(2 * y - 1e-6))), min(H, int(np.floor(2 * Y + 1.0e-6)) + 1)
        )
        l = ys * W + max(0, int(np.floor(2 * x - 1.0e-6)))
        r = ys * W + min(W, int(np.floor(2 * X + 1.0e-6)) + 1)
        return (
            np.concatenate([np.arange(i, j) for i, j in zip(self.off[l], self.off[r])])
            if len(l)
            else np.array([], int)
        )

    def at(self, p):
        x, y = p[:2]
        idx = self.subset((x, y, x, y))
        t = self.t[idx]
        if not len(t):
            return np.array([]), idx
        a = np.concatenate([t[:, :, :2], np.ones((*t.shape[:2], 1))], axis=2)
        bary = np.linalg.solve(
            a.transpose(0, 2, 1), np.broadcast_to([x, y, 1.0], (len(a), 3))[..., None]
        )[..., 0]
        sel = (bary >= -1.0e-7).all(1)
        return (t[sel, :, 2] * bary[sel]).sum(1), idx[sel]


if __name__ == "__main__":
    build(site)
    Surface(site)
