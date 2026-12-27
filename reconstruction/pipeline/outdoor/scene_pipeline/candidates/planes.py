"""Robust competing roof envelopes and supported gable joints from roofplanes/structure."""

import itertools

import numpy as np
import shapely as sh
from scipy.optimize import least_squares

from .topology import need


def stats(d):
    e = np.abs(d)
    need(np.isfinite(e).all() and len(e), "invalid evaluation set")
    return {
        "n": len(e),
        "median": np.median(e),
        "p90": np.quantile(e, 0.9),
        "p95": np.quantile(e, 0.95),
        "mae": e.mean(),
        "rmse": np.sqrt((e * e).mean()),
        "within30": np.mean(e <= 0.30),
        "within80": np.mean(e <= 0.80),
        "bias": np.median(d),
    }


def axes(poly):
    edges = np.diff(np.array(poly.minimum_rotated_rectangle.exterior.coords), axis=0)
    u = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    u = u / np.linalg.norm(u)
    if u[np.argmax(abs(u))] < 0:
        u = -u
    return np.array([[u[0], -u[1]], [u[1], u[0]]])


def rotate(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def local(T, x):
    return x[:, :2] @ np.asarray(T["R"]) - T["lo"]


def back(T, x):
    return (x + T["lo"]) @ np.asarray(T["R"]).T


def cost(e):
    # Penalize large errors, but a handful of tree or wall returns cannot determine the roof.
    return np.mean(0.07 * (np.sqrt(1 + (np.minimum(abs(e), 0.6) / 0.07) ** 2) - 1))


def normalized(P, rotation):
    b = sh.get_coordinates(P) @ rotation
    return {"R": rotation, "lo": b.min(0), "extent": np.ptp(b, axis=0)}


def surface(planes, xy):
    m = np.array(planes)
    return np.array(xy)[:, :2] @ m[:, :2].T + m[:, 2]


def fit(P, U):
    uv = U[:, :2]
    ctr = np.array(P.centroid.coords[0])
    X = uv - ctr
    z = U[:, 2]
    zm = np.median(z)
    spread = np.quantile(z, 0.9) - np.quantile(z, 0.1)
    starts = axes(P)
    trials = []

    def add(kind, M, rot, p):
        M = np.array(M, float)
        M[:, 2] -= M[:, :2] @ ctr
        val = surface(M, uv)
        res = val.min(1) - z
        ind = val.argmin(1)
        counts = np.bincount(ind, minlength=len(M))
        good = np.bincount(ind[abs(res) < 0.2], minlength=len(M))
        if np.min(good) < max(10, 0.035 * len(z)) or np.min(counts) < len(z) * 0.045:
            return
        # Require each extra face to improve robust absolute loss.
        score = cost(res) + 0.004 * (len(M) - 1)
        trials.append(
            {
                "kind": kind,
                "planes": M,
                "T": normalized(P, rot),
                "pars": p,
                "score": score,
                "support": good,
                "samples": counts,
                "fit": stats(res),
            }
        )

    def robust(f, p, lo, hi):
        q = np.clip(p, lo, hi)
        for sigma in [0.18, 0.045]:
            q = least_squares(
                f, q, loss="soft_l1", f_scale=sigma, bounds=(lo, hi), max_nfev=65, ftol=1.0e-9
            ).x
        return q

    pl = robust(
        lambda p: X @ p[:2] + p[2] - z, [0, 0, zm], [-0.88, -0.88, zm - 2], [0.88, 0.88, zm + 2]
    )
    add("deck" if np.linalg.norm(pl[:2]) < 0.08 else "shed", [pl], starts, pl)
    if spread > 0.22:
        # At the ridge, the two planes share elevation and longitudinal pitch.
        def gable(p):
            a, k, b, s1, s2, s3 = p
            R = starts @ rotate(a)
            u, v = R.T
            return np.array(
                [np.r_[u * s3 + v * s1, b - k * s1], np.r_[u * s3 - v * s2, b + k * s2]]
            )

        def hip(p):
            a, k1, k2, h, s1, s2, s3, s4 = p
            R = starts @ rotate(a)
            u, v = R.T
            return np.array(
                [
                    np.r_[u * s1, h - k1 * s1],
                    np.r_[-u * s2, h + k1 * s2],
                    np.r_[v * s3, h - k2 * s3],
                    np.r_[-v * s4, h + k2 * s4],
                ]
            )

        for alpha in np.arange(4) * np.pi / 4:
            span = np.ptp(X @ starts @ rotate(alpha), axis=0)
            s0 = spread * 2.4 / span[1]
            b = np.percentile(z, 93)
            maxerr = span[1] * 0.35
            a = robust(
                lambda p: surface(gable(p), X).min(1) - z,
                [alpha, 0, b, s0, s0, 0],
                [alpha - 0.7, -maxerr, zm - 0.1, 0.055, 0.055, -0.22],
                [alpha + 0.7, maxerr, zm + 2, 0.88, 0.88, 0.22],
            )
            R = starts @ rotate(a[0])
            add("gable", gable(a), R, a)
        for alpha in [0, 0.6]:
            span = np.ptp(X @ starts @ rotate(alpha), axis=0)
            b = np.percentile(z, 95)
            v1, v2 = 0.3 * span
            a = robust(
                lambda p: surface(hip(p), X).min(1) - z,
                [alpha, 0, 0, b + 0.07, 0.45, 0.45, 0.45, 0.45],
                [alpha - 0.8, -v1, -v2, zm - 0.1, 0.06, 0.06, 0.06, 0.06],
                [alpha + 0.8, v1, v2, zm + 2, 0.89, 0.89, 0.89, 0.89],
            )
            add("hip", hip(a), starts @ rotate(a[0]), a)
    need(len(trials), "no supported planes")
    coarse = min(trials, key=lambda q: q["score"])
    R = dict(
        coarse,
        optional=[],
        parts=[],
        trials=[{"kind": d["kind"], "score": d["score"], "n": d["samples"]} for d in trials],
    )
    T = R["T"]
    center = local(T, ctr.reshape(1, 2))[0]
    if R["kind"] == "hip":
        center += R["pars"][1:3]
    if R["kind"] == "gable":
        center[1] += R["pars"][1]
    R["cuts"] = [[1, center[0]], [0, center[1]]]
    R["center"] = center
    return R


def split_levels(R, X):
    if R["kind"] != "gable":
        return
    T = R["T"]
    uv = local(T, X)
    u, v = uv.T
    M = surface(R["planes"], X)
    which = M.argmin(1)
    e = X[:, 2] - M.min(1)
    levels = []
    for i in range(2):
        valid = (which == i) & (abs(e) < 0.70) & (abs(v - R["center"][1]) > 0.18)
        g = np.flatnonzero(valid)
        if len(g) < 50:
            continue

        def piece(id):
            r = e[id]
            mid = np.median(r)
            dev = abs(r - mid)
            return np.sum(np.minimum(dev, 0.32)), mid

        runs = [g]

        def support(q):
            if len(q) < 16 or np.ptp(u[q]) < 1.2 or np.ptp(v[q]) < 0.60:
                return False
            return len(np.unique(np.floor(2 * u[q]))) >= 4

        for _ in range(4):
            best = None
            for j, sub in enumerate(runs):
                v0, _z0 = piece(sub)
                for x in np.arange(u[sub].min() + 1.2, u[sub].max() - 1.2, 0.07):
                    left, right = sub[u[sub] < x], sub[u[sub] >= x]
                    if not (support(left) and support(right)):
                        continue
                    a, h = piece(left)
                    b, f = piece(right)
                    gain = v0 - a - b
                    if abs(h - f) < 0.115 or gain < max(1.35, len(sub) * 0.014):
                        continue
                    if best is None or gain > best[0]:
                        best = (gain, j, left, right)
            if best is None:
                break
            _s, j, a, b = best
            runs[j : j + 1] = [a, b]
        if len(runs) == 1:
            continue
        # Estimate the width of the break at the resolution of the development samples.
        steps = []
        knots = [-2.0]
        dz = [piece(runs[0])[1]]
        for a, b in itertools.pairwise(runs):
            x = (np.max(u[a]) + np.min(u[b])) * 0.5
            # A transition is an approximation between neighbouring supported elevations.
            # Stay within the same continuous envelope used by the coarse slope check.
            du, dv = np.array(R["planes"])[i, :2] @ np.array(T["R"])
            max_change = max(0.20, np.sqrt(max(0.02, 0.86**2 - dv**2)) - abs(du))
            width = max(
                0.145,
                np.clip(np.min(u[b]) - np.max(u[a]), 0.145, 0.32),
                abs(piece(a)[1] - piece(b)[1]) / max_change,
            )
            knots.extend([x - width / 2, x + width / 2])
            h, f = piece(a)[1], piece(b)[1]
            dz.extend([h, f])
            steps.append(
                {
                    "at": x,
                    "left": h,
                    "right": f,
                    "samples": [len(a), len(b)],
                    "transition": width,
                    "uncertainty": "interpolated transition from sampling resolution and continuous slope bound, not survey thickness",
                }
            )
        knots.append(T["extent"][0] + 2)
        dz.append(dz[-1])
        levels.append({"side": i, "values": [knots, dz], "steps": steps})
    R["levels"] = levels
    if levels:
        # Repeat the transverse check within each distinct span.
        knots = [0, *[q["at"] for r in levels for q in r["steps"]], T["extent"][0]]
        cuts = []
        for x, y in zip(sorted(knots), sorted(knots)[1:]):
            if y - x > 1.0:
                cuts.append([1, (x + y) * 0.5])
        cuts.append([0, R["center"][1] + (-1.0 if levels[0]["side"] == 0 else 1.0)])
        R["cuts"] = cuts


def learn(P, X):
    R = fit(P, X)
    split_levels(R, X)
    return R


def planes(R, xy):
    Z = surface(R["planes"], xy)
    if R.get("levels"):
        u = local(R["T"], xy)[:, 0]
        for rec in R["levels"]:
            Z[:, rec["side"]] += np.interp(u, *rec["values"])
    return Z


def predict(R, xy):
    return planes(R, xy).min(1)


def structure_lines(R):
    T = R["T"]
    L = np.linalg.norm(T["extent"]) * 3
    origin = np.array(R["center"])
    q = back(T, origin[None])[0]
    if R["kind"] == "hip":
        M = np.array(R["planes"])
        lines = []
        for a in (0, 1):
            for b in (2, 3):
                n = M[a, :2] - M[b, :2]
                ray = np.array([-n[1], n[0]])
                ray = ray / np.linalg.norm(ray)
                if M[a, :2] @ ray > 0:
                    ray = -ray
                lines.append(sh.LineString([q, q + L * ray]))
        return lines
    if R["kind"] != "gable":
        return []
    breaks = sorted({x for r in R.get("levels", []) for x in r["values"][0][1:-1]})
    ux = np.r_[-L, breaks, L]
    approx = back(T, np.c_[ux, np.zeros(len(ux))])
    M = planes(R, approx)
    delta = np.diff(np.array(R["planes"])[:, :2] @ np.array(T["R"])[:, 1])[0]
    y = (M[:, 0] - M[:, 1]) / delta
    ridge = back(T, np.c_[ux, y])
    out = [sh.LineString(ridge)]
    for x, c in zip(breaks, ridge[1:-1]):
        h = back(T, np.array([[x, -L], [x, L]]))
        out.append(sh.LineString([h[0], c, h[1]]))
    return out
