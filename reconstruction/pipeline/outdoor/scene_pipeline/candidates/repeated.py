"""Repeated spans from rhythm and bays. Bounded circular chords from profile and vault."""

import numpy as np
import shapely as sh
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.optimize import least_squares, minimize_scalar
from scipy.signal import find_peaks

from .planes import axes, local, rotate
from .topology import need


def binmed(x, z, m, q=0.5):
    need(len(x), "empty profile bin support")
    k = np.rint(x).astype(int).clip(0, m - 1)
    order = np.lexsort((z, k))
    k = k[order]
    start = np.r_[0, np.flatnonzero(np.diff(k)) + 1]
    cnt = np.diff(np.r_[start, len(k)])
    a = order[start + np.rint(q * (cnt - 1)).astype(int)]
    return np.interp(np.arange(m), k[start], z[a])


def frame(P, X):
    U = axes(P)
    c = sh.get_coordinates(P)

    def fit(R, x, z):
        box = c @ R
        box -= box.min(0)
        W, H = box.max(0)
        d = 0.15
        y = x[:, 1] / d
        pred = binmed(y, z, int(H / d) + 2, 0.38)
        err = abs(z - np.interp(y, np.arange(len(pred)), pred))
        good = (x[:, 0] > 1.2) & (x[:, 0] < W - 1.2) & (x[:, 1] > 1.2) & (x[:, 1] < H - 1.2)
        return np.minimum(err[good], 0.4).mean() if good.any() else np.inf

    sub = X[:: max(1, len(X) // 22000)]

    def loss(angle):
        R = U @ rotate(angle)
        return fit(R, sub[:, :2] @ R - (c @ R).min(0), sub[:, 2])

    values = np.arange(-0.04, 0.041, 0.005)
    candidates = [0, np.pi / 2]
    center = min(candidates, key=loss)
    scores = [loss(center + a) for a in values]
    need(np.isfinite(scores).any(), "no interior support for repeated bays")
    best = values[np.argmin(scores)] + center
    ref = minimize_scalar(
        loss, method="bounded", bounds=(best - 0.006, best + 0.006), options={"xatol": 0.00012}
    )
    angle = ref.x if ref.fun < loss(center) * 0.99 else center
    R = U @ rotate(angle)
    q = c @ R
    return {"R": R, "lo": q.min(0), "extent": np.ptp(q, axis=0), "angle": angle, "loss": ref.fun}


def trend(T, X, d=0.10):
    # Robust additive cross and along-bay profiles. Refit on non-protruding samples to limit bias.
    u, v = local(T, X).T
    z = X[:, 2]
    W, H = T["extent"]
    ax = np.arange(0, W + d, d)
    ay = np.arange(0, H + d, d)
    inside = (u > 1.25) & (u < W - 1.25) & (v > 1.35) & (v < H - 1.35)
    good = inside.copy()
    a = np.zeros(len(ax))
    for t in range(5):
        b = binmed(v[good] / d, (z - np.interp(u, ax, a))[good], len(ay), 0.26 if t == 0 else 0.45)
        b = smooth(b, 0.115 / d)
        err = z - np.interp(v, ay, b)
        a = smooth(binmed(u[good] / d, err[good], len(ax)), 1.45 / d)
        resid = err - np.interp(u, ax, a)
        good = inside & (abs(resid) < (0.37 if not t else 0.26))
    pk, info = find_peaks(-b, prominence=0.29, distance=int(1.7 / d))
    return {
        "u": ax,
        "v": ay,
        "along": a,
        "cross": b,
        "r": resid,
        "troughs": ay[pk],
        "peak_prom": info["prominences"],
    }


def resample(anchors, values, maxerr=0.02):
    # Polygonal simplification of a 1D elevation profile, preserving break heights
    def split(lo, hi):
        if hi - lo < 2:
            return [lo]
        x = anchors[lo : hi + 1]
        residual = abs(values[lo : hi + 1] - np.interp(x, anchors[[lo, hi]], values[[lo, hi]]))
        i = lo + int(np.argmax(residual))
        if residual[i - lo] <= maxerr:
            return [lo]
        return split(lo, i) + split(i, hi)

    idx = split(0, len(anchors) - 1) + [len(anchors) - 1]
    return np.array([anchors[idx], values[idx]])


def regular_bays(P, X):
    T = frame(P, X)
    p = trend(T, X)
    peaks = p["troughs"]
    need(len(peaks) >= 4, "No reliable series of roof valleys")
    period = np.median(np.diff(peaks))
    need(np.max(abs(np.diff(peaks) - period)) < 0.12 * period, "Irregular bay spacing")
    m, b = np.polyfit(np.arange(len(peaks)), peaks, 1)
    tr = b + m * np.arange(len(peaks))
    period = m
    return {"T": T, "troughs": tr, "period": period, "parts": []}, p


def fit_repeat(R, x):
    rot = np.asarray(R["T"]["R"])
    lo = np.asarray(R["T"]["lo"])
    S, T = (x[:, :2] @ rot - lo).T
    W, H = R["T"]["extent"]
    valley = np.array(R["troughs"])
    dist = float(np.median(np.diff(valley)))
    half = dist / 2
    need(len(valley) > 2 and np.ptp(np.diff(valley)) < 0.02 * dist, "support periodicity")
    t0 = valley[0]
    t1 = valley[-1]
    d = np.mod(T - t0, dist) - half
    inside = (S > 1.2) & (S < W - 1.2) & (T > t0) & (T < t1)
    need(inside.sum() > 80, "insufficient points")
    s = S - W * 0.5

    def z(q, d, s):
        h, grade, r = q
        return (
            h
            + grade * s
            + np.sqrt(1 + grade * grade) * (np.sqrt(np.maximum(0.0, r * r - d * d)) - r)
        )

    u = x[inside, 2]
    a = d[inside]
    b = s[inside]
    sel = np.linspace(0, len(u) - 1, min(len(u), 10000)).astype(int)
    fit = least_squares(
        lambda q: z(q, a[sel], b[sel]) - u[sel],
        [np.median(u) + 0.2, 0.0, dist],
        bounds=([-np.inf, -0.4, 1.01 * half], [np.inf, 0.4, 50.0 * dist]),
        loss="soft_l1",
        f_scale=0.08,
    )
    h, k, r = fit.x
    arc = np.arcsin(half / r)
    n = max(8, int(np.ceil(arc / np.arccos(1 - 0.0008 / r))))
    if n % 2:
        n += 1
    starts = np.empty(0)
    for j, t in enumerate(valley[:-1]):
        angles = np.linspace(-arc, arc, n + 1)
        xx = half + r * np.sin(angles)
        xx[0] = 0.0
        xx[-1] = dist
        starts = np.r_[starts, t + xx[:-1]]
    starts = np.r_[starts, t1]
    y = z(fit.x, np.mod(starts - t0, dist) - half, 0.0)
    fringe = []
    for direction, edge, width in [(-1, t0, t0), (1, t1, H - t1)]:
        distance = direction * (T - edge)
        reg = (
            (distance >= min(width * 0.55, 1.5))
            & (distance < width - 0.30)
            & (S > 1.0)
            & (S < W - 1.0)
        )
        q0 = float(np.median((x[:, 2] - s * k)[reg])) if reg.sum() >= 20 else h
        u0 = edge + direction * min(1.55, width * 0.6)
        if width > 0.35:
            starts = np.r_[starts, u0]
            y = np.r_[y, q0]
        fringe.append(
            {
                "t": u0,
                "z": q0,
                "n": int(reg.sum()),
                "support": "robust offset" if reg.sum() >= 20 else "raised to crest",
            }
        )
    ix = starts.argsort()
    starts = starts[ix]
    y = y[ix]
    err = abs(z(fit.x, a, b) - u)
    spec = {
        "origin": lo.tolist(),
        "rotation": rot.tolist(),
        "width": W,
        "run": H,
        "period": dist,
        "valleys": valley,
        "sagitta_limit": r * (1 - np.cos(arc / n)),
        "radius": r,
        "grade_axis": k,
        "height_at_mid": h,
        "n_facets_per_bay": n,
        "n": len(u),
        "modeling_med": np.median(err),
        "modeling_p90": np.quantile(err, 0.9),
        "fringe": fringe,
        "stations": starts,
        "profile": y,
    }

    def hs(X):
        a, b = (X[:, :2] @ rot - lo).T
        return np.interp(b, starts, y) + k * (a - W * 0.5)

    return spec, hs


def profile_end(width, edge, h0, t, u):
    # Width-independent 18 cm bins, fit at most four line segments on the complete end.
    valid = (t >= 0) & (t <= width)
    idx = np.flatnonzero(valid)
    if not len(idx):
        return np.array([width]), np.array([h0]), {"status": "unsupported end, inferred level"}
    rows = np.rint((t[idx] - 0.09) / 0.18).astype("i")
    T = []
    U = []
    for j in np.unique(rows):
        sub = idx[rows == j]
        if len(sub) < 12:
            continue
        T.append(float(np.median(t[sub])))
        U.append(float(np.median(u[sub])))
    if len(T) < 3:
        return (
            np.array([max(0.2, width * 0.50)]),
            np.array([float(np.median(u[valid]))]),
            {"status": "sparse end, inferred median"},
        )
    tt = np.array(T)
    z = np.array(U)
    # Starting at valley, fit a sparse hinge basis by available surveyed knots.
    end = float(tt[-1])
    outer = float(np.median(z[tt > end - 0.25]))
    stations = [0.0, end]
    values = [h0, outer]
    for j in range(3):
        err = z - np.interp(tt, stations, values)
        distance = np.min(abs(tt[:, None] - np.array(stations)[None, :]), axis=1)
        open0 = distance >= 0.32
        if not open0.any():
            break
        xi = np.argmax(abs(err) * open0)
        if abs(err[xi]) < 0.11:
            break
        stations.append(tt[xi])
        values.append(z[xi])
        sort = np.argsort(stations)
        stations = np.array(stations)[sort].tolist()
        values = np.array(values)[sort].tolist()
    B = np.zeros((len(tt), len(stations)))
    for j in range(len(stations)):
        B[:, j] = np.interp(tt, stations, np.eye(len(stations))[j])
    y = np.asarray(values)
    for _ in range(6):
        weights = np.minimum(1.0, 0.07 / np.maximum(0.0001, abs(B @ y - z))) ** 0.5
        goal = z - B[:, 0] * h0
        y[1:] = np.linalg.lstsq(B[:, 1:] * weights[:, None], goal * weights, rcond=None)[0]
    y[-1] = np.clip(y[-1], outer - 0.08, outer + 0.08)
    result = np.array(stations[1:])
    return (
        result,
        y[1:],
        {
            "status": "sparse planar transition",
            "sample_bins": len(tt),
            "n": len(idx),
            "knots": stations,
            "z": y,
            "med": np.median(abs(B @ y - z)),
        },
    )


def controlled(r, x):
    R = np.array(r["T"]["R"])
    lo = np.array(r["T"]["lo"])
    s, t = (x[:, :2] @ R - lo).T
    W, H = r["T"]["extent"]
    m = np.ones(len(x), bool)
    for p in r["parts"]:
        a, b = p["x"]
        c, d = p["y"]
        m &= ~((s > a - 0.12) & (s < b + 0.12) & (t > c - 0.12) & (t < d + 0.12))
    spec, _fun = fit_repeat(r, x[m])
    a, b = spec["valleys"][[0, -1]]
    xs = spec["stations"]
    ys = spec["profile"]
    k = spec["grade_axis"]
    keep = (xs >= a) & (xs <= b)
    xs = xs[keep]
    ys = ys[keep]
    clear = m & (s > 1.0) & (s < W - 1.0)
    u = x[clear, 2] - k * (s[clear] - W * 0.5)
    left, zl, lq = profile_end(a, a, ys[0], a - t[clear], u)
    right, zr, rq = profile_end(H - b, b, ys[-1], t[clear] - b, u)
    full = np.r_[a - left[::-1], xs, b + right]
    zh = np.r_[zl[::-1], ys, zr]
    spec.update(
        stations=full,
        profile=zh,
        fringe=[lq, rq],
        fit_support="exclude observed raised footprints before cylinder; sparse hinge approximation at two ends",
    )

    def h(x):
        a, b = (x[:, :2] @ R - lo).T
        return np.interp(b, full, zh) + k * (a - W * 0.5)

    return spec, h


def bay_shell(hull, x, model, profile, *, cylinder):
    from .panels import partition
    from .planes import back

    frame = model["T"]
    w, h = frame["extent"]
    if cylinder:
        spec, field = controlled(model, x)
        spec["kind"] = "repeat-cylinder"
        along = []
        cross = spec["stations"]
    else:
        # bays.learn's independent longitudinal/cross profiles. Cut at every slope break.
        a, dz = profile["u"], profile["along"]
        keep = (a > 3.0) & (a < w - 2.5)
        need(keep.any(), "insufficient along-bay support")
        longitudinal = resample(a, np.interp(a, a[keep], dz[keep]), 0.018)
        transverse = resample(profile["v"], profile["cross"], 0.026)
        along, cross = longitudinal[0], transverse[0]
        spec = {
            "kind": "parallel",
            "along": longitudinal,
            "cross": transverse,
            "troughs": model["troughs"],
            "period": model["period"],
            "T": frame,
        }

        def field(xy):
            u, v = local(frame, xy).T
            return np.interp(u, *longitudinal) + np.interp(v, *transverse)

    cuts = [
        sh.LineString(back(frame, np.array([[s, -1.0], [s, h + 1.0]]))) for s in along if 0 < s < w
    ]
    cuts.extend(
        sh.LineString(back(frame, np.array([[-1.0, t], [w + 1.0, t]]))) for t in cross if 0 < t < h
    )
    return partition(hull, cuts, field), spec
