"""Occlusion-aware contact inference. No precomputed risk models or manually marked windows."""

from collections import Counter, defaultdict
from functools import lru_cache

import fences
import numpy as np
import shapely as sh
from scene import (
    boxcells,
    cars,
    cells,
    data,
    dest,
    dump,
    hitcells,
    load,
    nominal,
    shell,
    site,
    xy,
)
from scipy import ndimage as ndi
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from support import around, boundaries, getsite, irls, local, plane_group, trace_coords


def gp(raw, wet, bld, hole, goal):
    # Robust planar trend + local Matern-3/2 residual, with larger nugget for isolated outliers.
    cen = np.argwhere(hole).mean(0)
    idx = np.argwhere(np.isfinite(raw) & ~hole)
    target = (goal - cen) * 0.5
    ng = len(goal)
    res = np.full((ng, 6), np.nan)
    idx = idx[ndi.distance_transform_edt(~hole)[tuple(idx.T)] <= 7.0]
    if len(idx) < 12:
        return res
    E = fences.fences(raw, wet, bld, 0.18)
    if E.any():
        idx = idx[
            ~fences.occludes(
                E, np.round(cen).astype(int)[None], idx[None], np.ones((1, len(idx)), bool)
            )[0]
        ]
    if len(idx) < 12:
        return res
    X = (idx - cen) * 0.5
    d = cdist(target, X)
    obs = raw[tuple(idx.T)]
    A = np.c_[X, np.ones(len(X))]
    beta, err = irls(A, obs, np.ones(len(obs)))
    if np.linalg.norm(beta[:2]) > 0.25:
        return res
    dev = obs - A @ beta

    def kern(x, y):
        a = cdist(x, y) * 1.17
        return (1 + a) * np.exp(-a)

    K = kern(X, X)
    noise = 0.65 + np.clip(err / 0.12 - 0.6, 0, 5) ** 2
    K.flat[:: len(X) + 1] += noise**2
    F = cho_factor(K, check_finite=False)
    Q = kern(X, target)
    alpha = cho_solve(F, Q, check_finite=False)
    base = np.c_[target, np.ones(len(target))] @ beta
    pred = base + alpha.T @ np.clip(dev, -0.30, 0.30)
    sig = np.sqrt(np.maximum(0, 1.0 - (alpha * Q).sum(0))) * 0.095
    residual = np.minimum(err, 0.5)
    w = (d + 0.25) ** -2
    w /= w.sum(1)[:, None]
    opposite = ((np.abs(dev) > 0.14) * w).sum(1)
    near = w @ residual
    count = (d <= 2.5).sum(1)
    return np.c_[pred, base, sig, near, opposite, count]


def variants(raw, wet, bld, hole, goal=None, context=None):
    goal = np.argwhere(hole) if goal is None else goal
    n = len(goal)
    C = fences.plane(raw, wet, goal, 5, fences.fences(raw, wet, bld, 0.18))
    u = C[:, 0]
    v = plane_group(raw, wet, bld, hole, goal)
    aux = np.full((n, 9), np.nan)
    p = np.full(n, np.nan)
    p0 = p.copy()
    if v is not None:
        p0 = v["pred"]
        p = np.where(v["accepted"], p0, np.nan)
        aux = np.c_[
            v["near"],
            v["gap"],
            v["spread"],
            np.tile(
                [v["n"], v["slope"], v["residual"][1], v["ratio"], v["cross"], v["usable"]], (n, 1)
            ),
        ]
    G = gp(raw, wet, bld, hole, goal)
    g = G[:, 0]
    # Study the competing estimator at exactly the same geometric positions whenever possible.
    valid = np.isfinite(u) | np.isfinite(p)
    h = np.where(np.isfinite(u), u, p)
    ok_p = np.isfinite(p)
    # Neither alternative is allowed to override a one-sided no-prediction.
    same = np.isfinite(u) & ok_p
    mix = np.where(same, 0.5 * (u + p), h)
    strong = valid & np.isfinite(g) & (abs(g - h) <= 0.085) & ((~same) | (abs(u - p) <= 0.09))
    strong &= (G[:, 3] <= 0.11) & (G[:, 4] < 0.22) & (np.isnan(C[:, 1]) | (C[:, 1] < 0.13))
    # Unconditional C and P have no decision privileges. Mix is the broad comparator and Safe is the baseline veto.
    pred = dict(
        C=u, P=p, GP=np.where(valid, g, np.nan), Mix=mix, Safe=np.where(strong, mix, np.nan)
    )
    # Explicitly exclude coordinates, absolute height, object IDs, hidden class and target observations.
    feat = np.c_[
        C[:, 1:6],
        np.linalg.norm(C[:, 6:], axis=1),
        aux,
        G[:, 2:],
        abs(h - g),
        abs(p0 - u),
        abs(h - p0),
        abs(h - G[:, 1]),
        abs(G[:, 1] - g),
        np.isfinite(u),
        ok_p,
        same,
        strong,
    ]
    if context is not None:
        idx = np.argwhere(np.isfinite(raw))
        if len(idx):
            d = cdist(goal, idx) * 0.5
            w = 1 / (d + 0.25) ** 2
            w[d > 4.5] = 0
            w /= np.maximum(1.0e-6, w.sum(1)[:, None])
            y = np.c_[*[m[tuple(idx.T)].astype("d") for m in context]]
            feat = np.c_[feat, w @ y]
        else:
            feat = np.c_[feat, np.ones((n, len(context))) * -1]
    return pred, np.nan_to_num(feat, nan=-1.0, posinf=999, neginf=-1), v, C, G


def ctx(Q, ix):
    return [Q[k][ix] for k in ["direct", "d_support", "d_az", "d_deep_hard", "d_softclash", "num"]]


def proposals(s, k, extra=0, trace_shift=0.0, auto=True):
    q = getsite(s)
    shape = q["obs"].shape
    H, W = shape
    poly = shell(s, k)
    centre = np.array(data(s)[5][k]["center"])
    lines = boundaries(s, centre) if auto else []
    u = boxcells(poly, shape, 13)
    y, x = np.divmod(u, W)
    ix = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    c = u.reshape(q["z"][ix].shape)
    foot = np.isin(c, hitcells(poly, shape))
    # Surrounding measurements in other parked footprints also cannot teach a parking surface.
    near = around(foot)
    hide = (
        foot.copy()
        if not extra
        else ndi.binary_dilation(foot, iterations=extra, structure=np.ones((3, 3)))
    )
    d = trace_coords(xy(c, W), lines)
    Z, wet, bld = local(q, ix, hide, "C", ban=d < trace_shift)
    # Exclude any geometrically contested material at the foot of a building or an ambiguous water edge.
    pos = np.argwhere(near)
    pts = tuple(pos.T)
    p, F, v, C, G = variants(Z, wet, bld, foot, pos, ctx(q, ix))
    R = np.nan_to_num(np.c_[G[:, 3] + abs(G[:, 0] - p["Mix"]), G[:, 2]], nan=1.0)
    cid = c[pts]
    border = d[pts]
    valid = (
        (border >= max(0.0, trace_shift))
        & ~q["wet"].ravel()[cid]
        & ~q["bld"].ravel()[cid]
        & q["e"].ravel()[cid]
    )
    val = p["Safe"]
    # One-way cap from pre-existing free-space checks. No correction by clamping to a ceiling.
    cap = q["cap"].ravel()[cid]
    capok = ~np.isfinite(cap) | (val <= cap + 0.12)
    ok = valid & np.isfinite(val) & capok
    wc = cells(nominal(s, k), W)
    assert np.isin(wc, cid).all()
    anchor_ids = c[np.isfinite(Z)]
    assert not np.isin(anchor_ids, c[foot]).any()
    vv = None
    pp = np.full(len(cid), np.nan)
    if v:
        vv = {
            key: t for key, t in v.items() if key not in ["indices", "excluded", "goal", "centre"]
        }
        vv.update(
            used=c[tuple(v["indices"].T)],
            rejected=c[tuple(v["excluded"].T)],
            centre_xy=(v["centre"][::-1] + [ix[1].start, ix[0].start] + 0.5) * 0.5,
        )
        if v["usable"]:
            lim = (v["spread"] <= 0.105) & (v["near"] <= 2.9) & (v["gap"] <= 255) & valid
            pp[lim] = v["pred"][lim]
    # Keep unresolved internal extrapolation for browsing only. It never increases reliable coverage.
    pick = np.where(np.isfinite(pp), pp, p["Mix"])
    allowed = valid & np.isfinite(pick) & (~np.isfinite(cap) | (pick <= cap + 0.18))
    preview = np.where(allowed, pick, np.nan)
    diag = dict(
        key=k,
        cells=cid,
        is_car=foot[pts],
        tread=wc,
        lines=[i for _, _, i in lines],
        edge=border,
        valid=valid,
        anchors=anchor_ids,
        anchor_direct=q["direct"].ravel()[anchor_ids],
        anchor_Z=Z[np.isfinite(Z)],
        P=vv,
        C=C,
        G=G,
        risk=R,
        solutions=p,
        approved=ok,
        estimate=val,
        preview=preview,
    )
    return diag


def run(s):
    records = {}
    for k in sorted(cars(s)):
        D = proposals(s, k)
        if D["lines"]:
            for shift in (-0.15, 0.15):
                alt = proposals(s, k, trace_shift=shift)
                D["approved"] &= alt["approved"] & (abs(alt["estimate"] - D["estimate"]) < 0.075)
        alt = proposals(s, k, extra=1)
        unstable = (
            alt["approved"]
            & np.isfinite(D["estimate"])
            & (abs(alt["estimate"] - D["estimate"]) >= 0.075)
        )
        D["approved"] &= ~unstable
        records[k] = D
    dump(dest(s) / "patches.json", records)


@lru_cache(None)
def patches(s):
    return load(dest(s) / "patches.json")


def arr(x):
    return np.asarray(x, dtype=float)


def mask_check(s, k, ct, h, W):
    from silhouettes import project_mask, split

    rows = split(s, k)[0]
    if len(rows) < 2:
        return set()
    X = np.c_[xy(ct, W), h.ravel()[ct]]
    n = np.zeros(len(ct), int)
    for r in rows:
        n += sh.contains_xy(sh.Polygon(r["mask"]).buffer(0), *project_mask(X, r).T)
    return set(ct[n >= max(2, len(rows) * 0.75)].tolist())


def compose(s):
    version = 2
    Q = getsite(s)
    H, W = Q["src"].shape
    A = data(s)[4]
    orig = Q["src"].copy()
    h = Q["elev"].astype(float).copy()
    src = orig.copy()
    cat = A["cls"].copy()
    red = np.zeros_like(orig)
    method = np.zeros_like(orig)
    valid = np.zeros_like(orig, bool)
    pending = np.zeros_like(orig, bool)
    shadow = np.zeros_like(orig, bool)
    owner = np.zeros_like(orig, dtype="i4")
    x0 = np.load(dest(s) / "support.npz")
    near = x0["near"]
    risk = np.zeros_like(h, dtype="f")
    contrad = Q["bad"] | (near < 2)
    eligible = (Q["direct"] | Q["weak"]) & ~contrad
    # Reject only affected faces. Intact observed geometry outside the overlay stays in place.
    wet = Q["wet"]
    block = Q["bld"]
    mask = ~(wet | block) & (orig > 0) & (orig != 3) & Q["e"]
    selections = defaultdict(list)
    obj_keys = [""]
    for k, D in patches(s).items():
        obj_keys.append(k)
        uncertain = False
        p = D["P"]
        coverage = mask_check(s, k, np.array(D["cells"]), h, W) if version >= 2 else set()
        for i, t in enumerate(D["cells"]):
            if not mask.flat[t] or not D["valid"][i]:
                continue
            car = D["is_car"][i]
            old = orig.flat[t]
            isobs = old == 1
            good = D["approved"][i] and not uncertain
            z = D["estimate"][i] if good else D["preview"][i]
            if (
                (z is None or (not good and car))
                and p is not None
                and p["usable"]
                and p["pred"][i] is not None
                and p["near"][i] <= 2.9
                and p["gap"][i] <= 255
            ):
                z = p["pred"][i]
            backup = False
            dirty = False
            if (
                version
                and car
                and p
                and p["n"] >= 16
                and p["stable"] >= 3
                and p["ratio"] >= 0.65
                and p["slope"] <= 0.145
            ):
                plane = p["pred"][i]
                if (
                    plane is not None
                    and p["gap"][i] <= 258
                    and p["near"][i] <= 2.9
                    and p["spread"][i] is not None
                    and p["spread"][i] < 0.165
                ):
                    if (
                        version >= 2
                        and isobs
                        and t in coverage
                        and h.flat[t] - plane > 0.21
                        and (Q["num"].flat[t] <= 4 or Q["bad"].flat[t])
                    ):
                        z = plane
                        dirty = True
                        good = False
                    if z is None and old == 4:
                        z = plane
                        backup = True
                        good = False
            strong = dirty or Q["d_veh"].flat[t] or Q["bad"].flat[t] or near.flat[t] < 2
            # Do not reclassify an undisturbed measured face or gain coverage by deleting it.
            if isobs and not strong:
                continue
            if (
                isobs
                and not car
                and not (
                    Q["d_veh"].flat[t]
                    or (near.flat[t] < 2)
                    or (strong and z is not None and abs(h.flat[t] - z) > 0.18)
                )
            ):
                continue
            if not car and not good and not isobs:
                continue
            if z is not None and Q["cap"].flat[t] + 0.18 < z:
                z = None
                good = False
            if z is None and (not isobs or not Q["d_veh"].flat[t]):
                continue
            if z is None and not Q["d_veh"].flat[t]:
                continue
            # Resolution order (a) footprint before halo (b) approved before tentative (c) lower risk first.
            pri = (int(car), int(good), int(z is not None), -D["risk"][i][0], -len(obj_keys))
            selections[t].append((pri, z, good, len(obj_keys) - 1, i, uncertain, backup, dirty))
    for t, items in selections.items():
        pri, z, good, j, i, uncertain, backup, dirty = max(items, key=lambda x: x[0])
        if z is not None and any(
            v[1] is not None and abs(v[1] - z) > 0.11 and v[0][0] == pri[0] for v in items
        ):
            good = False
            red.flat[t] |= 16
        if dirty:
            red.flat[t] |= 64
        if backup:
            red.flat[t] |= 128
        if uncertain:
            red.flat[t] |= 32
        if orig.flat[t] == 1:
            red.flat[t] |= (
                int(Q["d_veh"].flat[t])
                + 2 * int(Q["d_split"].flat[t] or Q["d_modes"].flat[t])
                + 4 * int(near.flat[t] < 2)
                + 8 * int(Q["num"].flat[t] < 2 and Q["d_support"].flat[t] < 3)
            )
            shadow.flat[t] = True
        if z is None:
            # an existing unsupported surface can remain a labelled display copy if no firm correction exists
            src.flat[t] = 4
            method.flat[t] = 3
            pending.flat[t] = True
        else:
            src.flat[t] = 2 if good else 4
            method.flat[t] = 1 if good else 2
            valid.flat[t] = bool(good)
            h.flat[t] = z
            cat.flat[t] = 2
            pending.flat[t] = not good
        owner.flat[t] = j
        risk.flat[t] = -pri[3]

    valid |= (src == 1) & eligible
    changed = method > 0
    assert not np.any(changed & (Q["wet"] | (orig == 0) | (orig == 3)))
    assert np.all(h[src == 1] == Q["elev"][src == 1])
    assert np.all((orig == 0) == (src == 0))
    assert not (shadow & ~changed).any()
    vals = dict(
        src=src,
        h=h,
        cls=cat,
        original=orig,
        original_h=Q["elev"],
        quarantine=shadow,
        why=red,
        changed=changed,
        owner=owner,
        keys=obj_keys,
        method=method,
        pending=pending,
        support=valid,
        risk=risk,
        old_direct=A["road_direct"],
        w=A["w"],
        level=A["level"],
        untouched=~changed,
        E=Q["e"],
    )
    print(
        s,
        "method n",
        np.bincount(method.ravel(), minlength=6),
        "quarantined",
        shadow.sum(),
        "inferred",
        np.sum(src == 2),
        "placeholder",
        np.sum(src == 4),
    )
    np.savez_compressed(dest(s) / "candidate_land.npz", **vals)

    dump(
        dest(s) / "terrain_ledger.json",
        dict(
            counts=Counter(
                str(int(a)) + ">" + str(int(b)) for a, b in zip(orig[changed], src[changed])
            ),
            quarantine=int(shadow.sum()),
            changed=int(changed.sum()),
            methods={
                "0": "unchanged",
                "1": "pavement inference",
                "2": "display fit",
                "3": "display demotion",
            },
            original_preserved=True,
        ),
    )


if __name__ == "__main__":
    run(site)
    compose(site)
