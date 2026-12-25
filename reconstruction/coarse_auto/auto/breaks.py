"""Discover straight height breaks from the fused cloud. No traced lines.
Look for a repeatable offset at the same along-edge stations; reject smooth continuous ramps.
The two fitted sides are inferred and never authorize tyre support.
"""

import numpy as np
from scene import cars, cells, dump, fused_cloud, obj, site, world
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from support import getsite


def axes(theta):
    u = np.array([np.cos(theta), np.sin(theta)])
    return u, np.array([-u[1], u[0]])


def seeds(s, q):
    # Examine both axes of all parked vehicles and gradient candidates on dry hard surfaces.
    for k in cars(s):
        v, f, M = obj(s, k)
        for i in (0, 1):
            theta = np.arctan2(M[1, i], M[0, i])
            u, n = axes(theta)
            r = abs((world(v, M)[:, :2] - M[:2, 3]) @ n).max()
            for sign in [-1, 1]:
                yield M[:2, 3] + sign * n * (r + 0.84), theta, "parking_boundary"
    mask = q["obs"] & ~q["wet"] & ~q["bld"] & ~q["occ"] & q["direct"]
    z = q["raw"]

    # Smooth only the voting field, then estimate elevations on unsmoothed cloud samples.
    def sm(a):
        return ndi.gaussian_filter(a.astype(float), 1.0)

    a = sm(mask)
    h = sm(np.where(mask, z, 0)) / np.maximum(a, 0.001)
    gy, gx = np.gradient(h)
    cot = np.hypot(gx, gy)
    peaks = (a > 0.67) & (cot >= 0.038) & (cot < 0.16) & (cot == ndi.maximum_filter(cot, size=7))
    for y, x in np.argwhere(peaks):
        yield np.array([x, y]) * 0.5 + 0.25, np.arctan2(-gx[y, x], gy[y, x]), "dry_edge"


def evaluate(A, c, theta, width=0.65):
    if len(A) < 65:
        return
    best = None
    for angle in theta + np.deg2rad([0, -4, 4, -8, 8]):
        u, n = axes(angle)
        t = (A[:, :2] - c) @ u
        d = (A[:, :2] - c) @ n
        for off in np.arange(-0.7, 0.71, 0.1):
            ds = d - off
            m = (abs(t) < 2.65) & (abs(ds) < width) & (abs(ds) > 0.065)
            js = [np.where(m & (ds * v > 0))[0] for v in (-1, 1)]
            if min(map(len, js)) < 20:
                continue
            # Median offset before spending time on two separate robust fits.
            if abs(np.median(A[js[0], 2]) - np.median(A[js[1], 2])) < 0.075:
                continue
            co = []
            errs = []
            counts = []
            occ = []
            inner = []
            for ix in js:
                G = np.c_[t[ix], np.ones(len(ix))]
                z = A[ix, 2]
                b = np.linalg.lstsq(G, z, rcond=None)[0]
                for _ in range(3):
                    e = abs(z - G @ b)
                    w = np.minimum(1.0, 0.035 / np.maximum(e, 0.001))
                    b = np.linalg.lstsq(G * w[:, None], z * w, rcond=None)[0]
                e = abs(z - G @ b)
                clean = e < 0.082
                use = ix[clean]
                if len(use) < 17 or clean.mean() < 0.73 or np.median(e) > 0.048 or abs(b[0]) > 0.12:
                    break
                co.append(b)
                errs.append(np.median(e))
                counts.append(len(use))
                occ.append(set(np.floor(t[use] / 0.65).astype(int)))
                inner.append(use[abs(ds[use]) < 0.285])
            if len(co) != 2 or len(occ[0] & occ[1]) < 4 or min(map(len, inner)) < 4:
                continue
            gap = np.polyval(co[0] - co[1], [-2.0, 0.0, 2.0])
            if (
                gap.min() * gap.max() <= 0
                or min(abs(gap)) < 0.073
                or max(abs(gap)) > 0.36
                or np.ptp(gap) > 0.145
            ):
                continue
            # Compare locations next to the crease with the entire band. A ramp loses its offset here.
            close = [np.median(A[j, 2] - b[0] * t[j]) for b, j in zip(co, inner)]
            if abs(close[0] - close[1]) < max(0.071, 0.66 * abs(gap[1])):
                continue
            if abs(gap[1]) < max(0.102, 1.8 * sum(errs)):
                continue
            # Admissible only if a continuous cross-slope predicts materially worse than the step.
            # Test disjoint 0.45 m strips, in addition to the near-edge check above.
            jj = np.concatenate(js)
            X = np.c_[t[jj], ds[jj], np.ones(len(jj))]
            Z = A[jj, 2]
            B = np.c_[X[:, [0, 2]], (ds[jj] > 0).astype(float), t[jj] * (ds[jj] > 0)]
            side = np.floor((t[jj] + 3) / 0.45).astype(int) % 2
            err = []
            for i in (0, 1):
                tr = side == i
                if min(tr.sum(), (~tr).sum()) < 10:
                    break
                one = []
                for H in (X, B):
                    b = np.linalg.lstsq(H[tr], Z[tr], rcond=None)[0]
                    for j in range(3):
                        w = np.minimum(1.0, 0.045 / np.maximum(0.001, abs(Z[tr] - H[tr] @ b)))
                        b = np.linalg.lstsq(H[tr] * w[:, None], Z[tr] * w, rcond=None)[0]
                    one.append(np.median(abs(H[~tr] @ b - Z[~tr])))
                err.append(one)
            if (
                len(err) < 2
                or np.mean(err, 0)[1] > 0.82 * np.mean(err, 0)[0]
                or max(e[1] - e[0] for e in err) > 0.008
            ):
                continue
            score = (
                min(abs(gap[1]), 0.19)
                - sum(errs)
                + 0.003 * len(occ[0] & occ[1])
                + 0.00014 * min(80, min(counts))
            )
            lo = max(-2.5, min(occ[0] & occ[1]) * 0.65)
            hi = min(2.5, (max(occ[0] & occ[1]) + 1) * 0.65)
            if hi - lo < 3.0:
                continue
            r = dict(
                origin=c,
                u=u,
                n=n,
                lo=lo,
                hi=hi,
                score=score,
                evidence=dict(
                    cut=off,
                    fits=co,
                    inliers=counts,
                    band_half_width=width,
                    strip_test=err,
                    median_error=errs,
                    jump_m=gap,
                    near_edge_m=close,
                ),
            )
            if best is None or score > best["score"]:
                best = r
    return best


def discover(s):
    q = getsite(s)
    cloud, cells0, _ = fused_cloud(s)
    m0 = q["obs"] & ~q["wet"] & ~q["bld"] & ~q["occ"]
    z = q["elev"].ravel()[cells0]
    valid = m0.ravel()[cells0] & (abs(cloud[:, 2] - z) < 0.38)
    X = cloud[valid]
    tree = cKDTree(X[:, :2])
    W = q["src"].shape[1]
    protect = q["wet"] | q["bld"] | (q["src"] == 0) | q["occ"]
    hard = q["direct"] | q["weak"]
    out = []
    seen = 0
    for c, theta, how in seeds(s, q):
        seen += 1
        ix = tree.query_ball_point(c, 3.6)
        A = X[ix]
        if len(A) < 65 or np.ptp(A[:, 2]) < 0.1:
            continue
        choices = [r for width in (0.36, 0.65) if (r := evaluate(A, c, theta, width))]
        r = max(choices, key=lambda v: v["score"]) if choices else None
        if not r:
            continue
        o = c + r["n"] * r["evidence"]["cut"]
        p = o + np.arange(r["lo"], r["hi"] + 0.5, 0.25)[:, None] * r["u"]
        t = cells((p[:, None, :] + np.arange(-0.50, 0.51, 0.25)[None, :, None] * r["n"]), W)
        if (
            np.any(t < 0)
            or np.any(t >= q["src"].size)
            or protect.ravel()[t].any()
            or hard.ravel()[t].mean() < 0.14
        ):
            continue
        # Mismatched exposed levels at either end may indicate a junction.
        r.update(seed=how)
        out.append(r)
    steps = []
    lines = []
    regions = []
    for r in sorted(out, key=lambda r: -r["score"]):
        o = r["origin"] + r["n"] * r["evidence"]["cut"]
        ends = np.array([o + r["u"] * t for t in (r["lo"], r["hi"])])
        line = LineString(ends)
        if any(line.distance(L) < 3.4 for L in regions):
            continue
        regions.append(line)
        steps.append(r)
        for sign in [-1, 1]:
            lines.append(dict(endpoints=ends, reference=o + sign * r["n"]))
    print("seeded", seen, "eligible", len(out), "steps", len(steps))
    dump("breaks.json", dict(seeds=seen, eligible=len(out), lines=lines, steps=steps))


if __name__ == "__main__":
    discover(site)
