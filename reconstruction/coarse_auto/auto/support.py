"""Geometry and appearance stay separate. All fitted heights use recorded elevations of unhidden, single-layer cells."""

from functools import lru_cache

import fences
import numpy as np
from scene import basefile, cars, dest, hitcells, inputs, load, shell
from scipy import ndimage as ndi


def nclose(z, ok):
    n = np.zeros(z.shape, "i1")
    B = np.pad(np.where(ok, z, np.nan), 1, constant_values=np.nan)
    for r in range(3):
        for c in range(3):
            if (r, c) != (1, 1):
                n += abs(z - B[r : r + z.shape[0], c : c + z.shape[1]]) <= 0.18
    return n


def around(a):
    return ndi.binary_dilation(a, structure=np.ones((3, 3), bool))


@lru_cache(None)
def getsite(s):
    g, _, a = inputs(s)
    wet = a["ambig"] | (a["w"] > 0)
    bld = np.load(basefile("built.npy"))
    p = np.load(basefile("plane.npz"))
    d = dict(np.load(dest(s) / "guards.npz"))
    H, W = a["src"].shape
    m = np.load(basefile("material_views.npz"))["evidence"].astype("i4")
    h, g1, b, dh, dg, db, views, deep, gray, green, brown, rain, foreground, visible = m.transpose(
        2, 0, 1
    )
    # Weak appearance supported by actual observations of neutral material; no extrapolated labels.
    clear = (views >= 2) & (rain * 3 < visible) & (foreground * 4 < visible * 3)
    shade = (gray >= 2) & (gray * 2 >= views) & (green * 2 < views) & (brown * 2 < views)
    clear &= shade | ((deep >= 3) & (gray >= 2) & (green * 3 < views) & (brown * 3 < views))
    observed = a["src"] == 1
    valid = observed & ~wet & ~bld & (g["num"] >= 2)
    direct = valid & a["road_direct"]
    # Weak only uses local ray counts, not relabelled/smoothed hard-class neighbours.
    extras = (
        valid
        & clear
        & (d["support"] >= 3)
        & (d["az"] >= 2)
        & (d["car"] * 2 < d["views"])
        & ~((a["material_source"] == 1) & (a["cls"] != 2))
    )
    weak = extras & ~direct
    occ = np.zeros_like(observed)
    for k in cars(s, True):
        occ.flat[hitcells(shell(s, k), occ.shape)] = True
    bad = d["bad"]
    z = p["z"].astype(float)
    Q = dict(
        z=z,
        obs=observed,
        wet=wet,
        bld=bld,
        bad=bad,
        direct=direct,
        weak=weak,
        occ=occ,
        raw=g["f"][1].astype(float),
        src=a["src"],
        e=p["e"],
        cap=a["cap"],
        material=a["material_source"],
        alt=valid & (a["cls"] == 2) & (d["support"] >= 3),
        elev=a["h"],
        num=g["num"],
        cls=a["cls"],
        **{"d_" + k: v for k, v in d.items()},
    )

    return Q


def support(s):
    Q = getsite(s)
    obs = Q["obs"]
    near = nclose(Q["z"], obs)
    valid = (near >= 2) & ~Q["bad"]
    O = obs & ~valid
    z = Q["z"]
    np.where(Q["direct"] & valid, z, np.nan)
    freeze = dict(
        masked=Q["occ"],
        old=Q["src"],
        quarantine=O,
        near=near,
        direct=Q["direct"],
        weak=Q["weak"],
        valid=valid,
        heights=z,
        raw=Q["raw"],
        dry=~Q["wet"] & ~Q["bld"],
        anchors=(Q["weak"] | Q["direct"]) & valid & ~Q["occ"],
        orientation_groups=Q["d_az"],
        depth_confirmations=Q["d_support"],
    )
    np.savez_compressed(dest(s) / "support.npz", **freeze)
    print(
        s,
        "obs",
        obs.sum(),
        "caution",
        O.sum(),
        "direct",
        Q["direct"].sum(),
        "anchors",
        freeze["anchors"].sum(),
        "weak",
        (Q["weak"] & freeze["anchors"]).sum(),
    )
    return freeze


def local(Q, ix, hole, style="C", poison=False, ban=None):
    z = Q["z"][ix].copy()
    obs = Q["obs"][ix].copy()
    raw = Q["raw"][ix].copy()
    wet = Q["wet"][ix].copy()
    bld = Q["bld"][ix].copy()
    # The locked reference is not used here. Re-evaluate the only neighbourhood predicates after masking.
    if style == "D":
        sel = Q["direct"][ix].copy()
    elif style == "A":
        sel = Q["direct"][ix] | Q["alt"][ix]
    elif style == "U":
        sel = Q["direct"][ix].copy()
    else:
        sel = Q["direct"][ix] | Q["weak"][ix]
    bad = Q["bad"][ix].copy()
    occ = Q["occ"][ix].copy()
    if poison:
        z[hole] = -913.0
        obs[hole] = True
        raw[hole] = 742.0
        wet[hole] = True
        bld[hole] = True
        bad[hole] = True
        sel[hole] = True
        occ[hole] = True
    obs[hole] = False
    z[hole] = np.nan
    wet[hole] = False
    bld[hole] = False
    sel[hole] = False
    occ[hole] = False
    if style != "O":
        if ban is not None:
            sel &= ~ban
        if style != "U":
            sel &= ~bad & (nclose(z, obs) >= 2)
        if style not in ["D", "U"]:
            sel &= ~occ
    raw[~sel] = np.nan
    return raw, wet, bld


@lru_cache(None)
def survey(s):
    return load(dest(s) / "breaks.json")


def boundaries(s, centre):
    # Traces have a bounded domain of applicability. No vehicle identifier in inference.
    out = []
    for i, row in enumerate(survey(s)["lines"]):
        p, v = np.array(row["endpoints"])
        d = v - p
        L = np.linalg.norm(d)
        d /= L
        n = np.r_[-d[1], d[0]]
        if n @ (row["reference"] - p) < 0:
            n *= -1
        dist = (centre - p) @ n
        t = (centre - p) @ d
        if 0 < t < L and 0 < dist < 3.4:
            out.append((p, n, i))
    return out


def trace_coords(pts, lines):
    if not lines:
        return np.ones(pts.shape[:-1]) * np.inf
    return np.min(np.stack([(pts - p) @ n for p, n, i in lines], axis=-1), -1)


def irls(A, z, wt, delta=0.06):
    w = wt.copy()
    reg = np.diag([1.0e-5, 1.0e-5, 1.0e-9])
    for _ in range(6):
        B = A.T * w
        beta = np.linalg.solve(B @ A + reg, B @ z)
        r = abs(z - A @ beta)
        w = wt * np.minimum(1.0, delta / np.maximum(0.001, r))
    return beta, r


def plane_group(raw, wet, bld, hole, target=None, restrict=True):
    # Fit a single patch by direction-balanced, bounded-influence regression. Never use chassis height or tyre contacts.
    yy, xx = np.indices(hole.shape)
    H, W = hole.shape
    goal = np.argwhere(hole) if target is None else np.asarray(target)
    cen = np.argwhere(hole).mean(0)
    idx = np.argwhere(np.isfinite(raw) & ~wet & ~bld & ~hole)
    if len(idx) < 12:
        return None
    dt = ndi.distance_transform_edt(~hole) * 0.5
    idx = idx[dt[tuple(idx.T)] <= 3.25]
    if len(idx) < 12:
        return None
    c = np.round(cen).astype(int)
    E = fences.fences(raw, wet, bld, 0.18)
    if E.any():
        blocked = fences.occludes(E, c[None, :], idx[None], np.ones((1, len(idx)), bool))[0]
        idx = idx[~blocked]
    if len(idx) < 12:
        return None
    X = (idx - cen) * 0.5
    Z = raw[tuple(idx.T)]
    dist = dt[tuple(idx.T)]
    theta = np.arctan2(X[:, 0], X[:, 1])
    sector = (np.floor(theta * 4 / np.pi + 0.5).astype(int)) % 8
    n = np.bincount(sector, minlength=8)
    secw = 1 / np.sqrt(np.maximum(2, n[sector]))
    w = secw / (0.65 + dist**2)
    A = np.column_stack([X, np.ones(len(Z))])
    beta, e = irls(A, Z, w)
    good = e < 0.145
    # Refit on a dominant stratum. Keep the rejected elevations as diagnostics.
    if good.sum() < 12:
        return None
    beta, e = irls(A, Z, w * good)
    good = e < 0.145
    if good.sum() < 12:
        return None
    slopes = np.linalg.norm(beta[:2])
    rng = np.percentile(e[good], [50, 90])
    ratio = good.mean()
    cross = np.linalg.eigvalsh(np.cov(X[good].T)).min()
    r = np.bincount(sector[good], minlength=8)
    d = (goal - cen) * 0.5
    T = np.c_[d, np.ones(len(d))]
    pred = T @ beta
    # Treat a sparse or ambiguous fit strictly as a display suggestion.
    main = (
        ratio >= 0.78
        and slopes <= 0.155
        and rng[1] <= 0.105
        and cross >= 0.45
        and (r > 0).sum() >= 4
    )
    check = []
    for section in range(4):
        train = good & (sector // 2 != section)
        if train.sum() >= 8 and np.linalg.eigvalsh(np.cov(X[train].T)).min() > 0.08:
            ck = irls(A[train], Z[train], w[train])[0]
            check.append(T @ ck)
    if len(check) >= 3:
        spread = abs(np.array(check) - pred).max(0)
    else:
        spread = np.full(len(goal), np.inf)
    diff = X[good][None] - d[:, None]
    phi = np.sort(np.arctan2(diff[:, :, 0], diff[:, :, 1]), axis=1)
    gap = np.rad2deg(np.diff(np.c_[phi, phi[:, 0] + np.pi * 2], axis=1).max(1))
    near = np.linalg.norm(diff, axis=2).min(1)
    waterdist = (
        ndi.distance_transform_edt(~wet)[tuple(goal.T)] * 0.5
        if wet.any()
        else np.full(len(goal), np.inf)
    )
    # Directional gap catches one-sided extrapolation even if an overall patch is well supported.
    accept = (
        main
        & (spread <= 0.06)
        & (near <= 2.25)
        & (gap <= 168)
        & (waterdist > np.maximum(1.5, near + 0.5))
    )
    if restrict:
        accept &= ~(wet | bld)[tuple(goal.T)]
    return dict(
        fit=beta,
        centre=cen,
        goal=goal,
        pred=pred,
        accepted=accept,
        usable=main,
        indices=idx[good],
        excluded=idx[~good],
        residual=rng,
        ratio=ratio,
        slope=slopes,
        n=good.sum(),
        gap=gap,
        near=near,
        spread=spread,
        cross=cross,
        stable=len(check),
        sectors=r,
    )
