"""Generate dry-ground-only pose priors independently of wheel heights and outer evaluation rings."""

from functools import lru_cache

import numpy as np
import shapely as sh
from contact import groups
from scene import asf, cars, data, dest, dump, shell, site, xy
from scipy.spatial import cKDTree
from support import boundaries, getsite, trace_coords
from surface import Surface

s = site


@lru_cache(None)
def unmodified_faces(s):
    d = dict(np.load(dest(s) / "surface_faces.npz"))
    d["revision"] = np.zeros(len(d["cell"]), "i1")
    return d


@lru_cache(None)
def unmodified_terrain(s):
    return Surface(s, F=unmodified_faces(s))


@lru_cache(4)
def sources(s):
    D = dict(np.load(dest(s) / "support.npz"))
    g = getsite(s)
    T = unmodified_faces(s)
    c = np.flatnonzero(
        D["anchors"] & D["valid"] & (g["num"] >= 3) & ~g["wet"] & ~g["occ"] & ~g["bld"]
    )
    w = T["shape"][1]
    valid = np.bincount(T["cell"], weights=T["source"] != 1, minlength=np.prod(T["shape"])) == 0
    c = c[valid[c]]
    x = xy(c, w)
    z = g["elev"].ravel()[c]
    assert np.isfinite(z).all()
    return x, z, c, g["direct"].ravel()[c], cKDTree(x)


def trend(s, k):
    x, z, c, hard, tree = sources(s)
    center = np.array(data(s)[5][k]["center"])
    subset = np.array(tree.query_ball_point(center, 10.0), int)
    lines = boundaries(s, center)
    if not len(subset):
        return
    if lines:
        subset = subset[trace_coords(x[subset], lines) > 0.04]
    if len(subset) < 28:
        return
    t = x[subset] - center
    u = z[subset]
    a = np.c_[t, np.ones(len(t))]
    r = np.linalg.norm(t, axis=1)
    theta = np.arctan2(t[:, 1], t[:, 0])
    direction = np.floor(theta * 4 / np.pi + 0.5).astype(int) % 8
    weight = (
        np.where(hard[subset], 1.0, 0.45)
        * np.exp(-r / 5)
        / np.sqrt(np.maximum(10, np.bincount(direction)[direction]))
    )
    if len(set(direction)) < 3 or np.linalg.eigvalsh(np.cov(t.T))[0] < 0.75:
        return

    def plane(w):
        w = w / w.sum()
        z0 = np.median(u)
        b = np.r_[0.0, 0.0, z0]
        np.cov(t.T, aweights=w)
        penalty = np.diag([1.60, 1.60, 1.0e-9])
        for h in (0.35, 0.26, 0.20, 0.14, 0.115, 0.105, 0.10, 0.10, 0.10, 0.10):
            e = u - a @ b
            U = a.T * (w / (1 + (e / h) ** 2))
            b = np.linalg.solve(U @ a + penalty, U @ u)
        return b

    b = plane(weight)
    e = abs(u - a @ b)
    good = e < 0.18
    stats = np.percentile(e, [50, 75, 90])
    n = good.sum()
    if n < 18 or len(set(direction[good])) < 3:
        return
    nearby = r < 4.2
    sg = np.average(good, weights=weight)
    zeta = np.linalg.norm(b[:2])
    # Low-support and multiple-depth landscapes stay unmodified. Store omissions and spread explicitly.
    return dict(
        center=center,
        beta=b,
        inliers=n,
        proportion=sg,
        anchor=c[subset],
        median=stats[0],
        residuals=stats,
        close=np.percentile(e[nearby], [50, 90]) if nearby.any() else None,
        nclose=int(nearby.sum()),
        slope=zeta,
        applicable=bool(
            sg >= 0.53 and zeta <= 0.10 and nearby.sum() >= 6 and np.median(e[nearby]) <= 0.18
        ),
    )


def newprofile(s):
    if not cars(s):
        dump("platform.json", {})
        np.savez_compressed("platform.npz")
        return
    S = unmodified_terrain(s)
    a = unmodified_faces(s)
    land = dict(np.load(dest(s) / "terrain_input.npz"))
    R = getsite(s)
    v = S.t.reshape(-1, 3)
    _, J, I = np.unique(v, axis=0, return_index=True, return_inverse=True)
    U = v[J]
    I = I.reshape(-1)
    own = land["owner"].ravel()[S.c]
    land["keys"][own]
    # Every incident face must be temporary. Protect the entire matched riser and era controls.
    movable = (
        (S.src == 4)
        & (a["method"] != 6)
        & ~S.ok
        & (S.D == 0)
        & (R["e"].ravel()[S.c])
        & (~R["wet"].ravel()[S.c])
        & ~R["bld"].ravel()[S.c]
    )
    ok = np.ones(len(U), bool)
    ok[I[np.repeat(~movable, 3)]] = False
    if len(S.wall):
        ok[cKDTree(U).query(S.wall.reshape(-1, 3))[1]] = False
    # Include unassigned display-only terrain under a unique footprint; never include an observed vertex or a riser.
    seed = np.where((a["method"] == 2) & (own > 0), own, 0).astype("i")
    claim = np.zeros(len(seed), "i")
    for k in cars(s):
        poly = shell(s, k).buffer(0.16)
        ii = S.subset(poly.bounds)
        inside = sh.contains_xy(poly, *S.t[ii, :, :2].mean(1).T) & movable[ii]
        u = ii[inside]
        n = list(land["keys"]).index(k)
        claim[u] = np.where((claim[u] == 0) | (claim[u] == n), n, -1)
    seed = np.where((seed == 0) & (claim > 0), claim, seed)
    seed[claim == -1] = 0
    V = np.repeat(seed, 3)
    count = np.bincount(I, weights=(V > 0), minlength=len(U))
    near = np.bincount(I, weights=V, minlength=len(U)) / np.maximum(count, 1)
    sq = np.bincount(I, weights=V * V, minlength=len(U)) / np.maximum(count, 1)
    active = ok & (count >= 1) & (sq - near * near < 0.0001)
    label = land["keys"][np.where(active, np.rint(near), 0).astype(int)]
    assert (label[~ok] == "").all()
    # The cap of any incident cell takes precedence over this visual regularizer.
    cap = R["cap"].ravel()[S.c]
    ceiling = np.full(len(U), np.inf)
    np.minimum.at(ceiling, I, np.repeat(np.where(np.isfinite(cap), cap + 0.18, np.inf), 3))
    # Protect all original face centroids that already have evidence.
    out = {}
    ids = {}
    hyps = {}
    x, z, c, hard, tree = sources(s)
    for k in cars(s):
        d = trend(s, k)
        j = np.flatnonzero(label == k)
        row = dict(trend=d, available=len(j))
        out[k] = row
        if d is None or not d["applicable"] or len(j) < 3:
            continue
        C = np.array(d["center"])
        coef = d["beta"]
        shape = shell(s, k)
        g = U[j, :2]
        bound = boundaries(s, C)
        edge = trace_coords(g, bound) > 0.06
        pred = (g - C) @ coef[:2] + coef[2]
        x0 = U[j, 2]
        # Retain the original provisional central datum within +/- 9 cm. This datum comes only from the terrain field.
        bias = np.median(x0 - pred)
        if abs(bias) > 0.33:
            continue
        constrained = pred + np.clip(0.55 * bias, -0.09, 0.09)
        test = constrained <= ceiling[j]
        target = np.where(edge & test, constrained, x0)
        keep = abs(x0 - target) <= 0.29
        pred = np.where(keep, target, x0)
        # Continuous clipping by vertex. No independent vertices at cell borders.
        delta = np.clip(pred - x0, -0.18, 0.18)
        delta = np.where(abs(delta) > 0.0002, delta, 0.0)
        if not (delta != 0).any():
            continue
        row.update(
            bias=bias,
            changed=int((delta != 0).sum()),
            range=np.percentile(delta, [0, 10, 50, 90, 100]),
        )
        # A second hypothesis treats the interior of the existing parking mask as a single surface on display.
        # Untouched physical steps, protected dry observations and neighbouring geometry bound the transition.
        apron = sh.covers(shape.buffer(0.075), sh.points(g))
        deck = np.where(edge & test & apron & (abs(target - x0) < 0.58), target - x0, delta)
        # Additional screened local-datum extension for isolated spikes in the provisional apron.
        vicinity = sh.covers(shape.buffer(0.245), sh.points(g))
        smooth = np.where(edge & test & vicinity & (abs(target - x0) < 1.4), target - x0, delta)
        # Use the sampled spread of dry elevations around the footprint. The measured
        # upper quartile can bridge a low, one-sided extrapolation onto a raised apron.
        # All arms are fixed before any pose is evaluated. No geometry in them is evidence.
        aidx = tree.query_ball_point(C, 5.5)
        residual = z[aidx] - ((x[aidx] - C) @ coef[:2] + coef[2])
        residual = residual[abs(residual) < 0.18]
        high = np.clip(np.percentile(residual, 75), 0, 0.058) if len(residual) >= 15 else 0.0
        row["dry_q75"] = high
        datum = (g - C) @ coef[:2] + coef[2]

        def extend(proposed):
            return np.where(
                edge & vicinity & (abs(proposed - x0) < 1.40) & (proposed <= ceiling[j]),
                proposed - x0,
                delta,
            )

        clipped = extend(datum + np.clip(bias * 0.12, -0.03, 0.03))
        for name, y in [
            ("full", delta),
            ("half", 0.5 * delta),
            ("apron", deck),
            ("screen", smooth),
            ("firm", clipped),
            ("level", extend(datum)),
            ("upper", extend(datum + high)),
        ]:
            idx = np.flatnonzero(np.isin(I, j))
            ix = np.searchsorted(j, I[idx])
            assert np.array_equal(j[ix], I[idx])
            hyps[k + "_" + name] = asf(x0[ix] + y[ix])
            ids[k] = idx
    for k, i in ids.items():
        hyps[k + "_idx"] = i
    print(
        "vertices",
        len(U),
        "free",
        active.sum(),
        "proposed",
        len(ids),
        "changed",
        sum(q.get("changed", 0) for q in out.values()),
        flush=True,
    )
    dump(dest(s) / "platform.json", out)
    np.savez_compressed(dest(s) / "platform.npz", **hyps)


def apply_parking(s, picks):
    a = unmodified_faces(s)
    d = dict(a)
    d["tri"] = a["tri"].copy()
    d["revision"] = a["revision"].copy()
    z = d["tri"].reshape(-1, 3)
    b = np.load(dest(s) / "platform.npz")
    affected = np.zeros(len(z), bool)
    for k, h in picks.items():
        if h == "base":
            continue
        ix = b[k + "_idx"]
        assert not affected[ix].any()
        affected[ix] = True
        source = b
        z[ix, 2] = source[k + "_" + h]
    moved = (d["tri"] != a["tri"]).any((1, 2))
    d["revision"][moved] = 2
    assert np.all((a["source"][moved] == 4) & ~a["allowed"][moved])
    return d


if __name__ == "__main__":
    newprofile(site)
    for k in cars(site):
        groups(site, k)
