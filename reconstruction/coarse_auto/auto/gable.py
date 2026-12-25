"""Automatic competing local roof hypotheses. Fit only a subset of fused spatial tiles.
Keep all validation cells fixed. Alternate cameras share alignment, not independent truth."""

from collections import Counter

import numpy as np
import shapely as sh
from scene import boxcells, data, dest, dump, fused_cloud, load, mesh, site, xy
from scipy.optimize import least_squares


def plane_z(x, f):
    x = np.asarray(x)
    v = (x - f["centre"]) @ f["slope"] + f["bias"]
    if f["kind"] == "gable":
        v -= np.abs((x - f["centre"]) @ f["normal"] - f["offset"]) * f["pitch"]
    return v


def fit(p, X, z):
    c = np.array(p.centroid.coords[0])
    A = X - c
    Y = np.c_[A, np.ones(len(A))]
    med = np.median(z)
    q = least_squares(lambda w: Y @ w - z, [0, 0, med], loss="soft_l1", f_scale=0.08)
    linear = dict(kind="linear", slope=q.x[:2], centre=c, bias=q.x[2])
    candidates = []
    rect = np.diff(np.array(p.minimum_rotated_rectangle.exterior.coords), axis=0)
    for v in rect[:2]:
        theta = np.arctan2(v[1], v[0])
        n = v / np.linalg.norm(v)
        a = A @ n
        lo, hi = np.percentile(a, [3, 97])
        if hi - lo < 2.2:
            continue

        def pars(w):
            t, off, slope, h, A1, A2 = w
            return dict(
                kind="gable",
                normal=np.r_[np.cos(t), np.sin(t)],
                offset=off,
                centre=c,
                pitch=slope,
                bias=h,
                slope=np.array([A1, A2]),
            )

        def fn(w):
            return np.r_[z - plane_z(X, pars(w)), 0.52 * (w[0] - theta), 1.10 * w[4:6]]

        for t0 in [0.4, 0.6]:
            b = least_squares(
                fn,
                [theta, lo + t0 * (hi - lo), 0.31, med + 0.46, 0, 0],
                loss="soft_l1",
                f_scale=0.105,
                bounds=(
                    [theta - 0.26, lo + 0.25 * (hi - lo), 0.10, med - 0.15, -0.12, -0.12],
                    [theta + 0.26, lo + 0.75 * (hi - lo), 0.85, med + 3.5, 0.12, 0.12],
                ),
                max_nfev=30,
            )
            model = pars(b.x)
            pred = plane_z(X, model)
            d = abs(z - pred)
            a1 = A @ model["normal"] - model["offset"]
            good = d < 0.22
            if min(((a1 > 0) & good).sum(), ((a1 < 0) & good).sum()) < 0.20 * len(d):
                continue
            candidates.append((np.mean(np.minimum(0.55, d)), model))
    best = min(candidates, key=lambda x: x[0])[1] if candidates else None
    return linear, best


def tests(s):
    X, c, org = fused_cloud(s)
    a = data(s)[4]
    W = a["src"].shape[1]
    table = np.load(dest(s) / "views.npz")["stats"]
    view = table[:, 0].astype(int)
    idx = table[:, 1].astype(int)
    za = table[:, 3]
    stats = table[:, 2]
    out = {}
    data0 = {}
    recs = load(dest(s) / "lowrise_screen.json")
    from scipy.spatial import cKDTree

    t = cKDTree(X[:, :2])
    for k, q in data(s)[5].items():
        if q["cls"] != "building":
            continue
        poly = sh.from_geojson(q["polygon"])
        top = q["top"]
        base = q["bottom"]
        xx = poly.bounds
        rec = dict(
            baseline=top,
            bottom=base,
            accepted=False,
            screen="existing ridge / clipped / existence or footprint unresolved",
        )
        out[k] = rec
        if (
            q.get("ridge")
            or q.get("roof_form") == "ridge"
            or q.get("clipped")
            or len(poly.interiors)
            or q["status"] == "candidate"
        ):
            continue
        old = mesh(s, k)[0]
        if np.unique(old[:, 2]).size != 2:
            rec["screen"] = "multi-height"
            continue
        A = X[t.query_ball_point(poly.centroid.coords[0], np.hypot(xx[2] - xx[0], xx[3] - xx[1]))]
        low = max(base + 1.65, top - 1.85)
        A = A[
            (A[:, 2] > low)
            & (A[:, 2] < top + 1.5)
            & sh.contains_xy(poly.buffer(-0.19), A[:, 0], A[:, 1])
        ]
        bins = np.floor(A[:, :2] * 4).astype(int)
        if len(A) < 60:
            rec["screen"] = "not enough samples"
            continue
        # One median per 25 cm bin; split spatially by metre, never random points on the same tile.
        order = np.lexsort((A[:, 2], bins[:, 1], bins[:, 0]))
        B = A[order]
        u = bins[order]
        start = np.r_[0, np.where((np.diff(u, axis=0) != 0).any(1))[0] + 1]
        n = np.diff(np.r_[start, len(A)])
        J = start + (n - 1) // 2
        U = B[J]
        b = u[J]
        ii = ((b[:, 0] // 4 + 2 * (b[:, 1] // 4)) % 3) == 0
        coverage = len(U) * 0.0625 / poly.area
        rec.update(n=len(U), covered=coverage, holdout=int(ii.sum()))
        if ii.sum() < 22 or (~ii).sum() < 46 or coverage < 0.31:
            rec.update(screen="limited coverage")
            continue
        z = U[:, 2]
        p = U[:, :2]
        linear, gable = fit(poly, p[~ii], z[~ii])
        oldsym = dict(
            kind="level", slope=np.zeros(2), centre=np.array(poly.centroid.coords[0]), bias=top
        )
        flat = oldsym.copy()
        flat["bias"] = np.median(z[~ii])
        # Preserve the original mesh for flat adjustment alone. Compare the gable against both a new flat and a linear plane.
        models = dict(old=oldsym, offset=flat, shed=linear)
        if gable:
            models["gable"] = gable
        stats_fit = {}
        for key, f in models.items():
            err = abs(z - plane_z(p, f))
            stats_fit[key] = dict(
                training=np.percentile(err[~ii], [50, 90]),
                test=np.percentile(err[ii], [50, 90]),
                over=np.mean(err[ii] > 0.3),
            )
        rec.update(model=models, scores=stats_fit)
        # Competing monocline and folded plane. Select form on fitting cells only.
        best = (
            "gable"
            if gable
            and stats_fit["gable"]["training"][0] + 0.025 < stats_fit["shed"]["training"][0]
            else "shed"
        )
        model = models[best]
        rec["chosen"] = best
        e = plane_z(np.array(poly.exterior.coords), model)
        ref = np.array(stats_fit["old"]["test"])
        target = np.array(stats_fit[best]["test"])
        offset = np.array(stats_fit["offset"]["test"])
        c0 = boxcells(poly, a["src"].shape)
        ok = sh.contains_xy(poly.buffer(-0.45), *xy(c0, W).T)
        rr = np.isin(idx, c0[ok]) & (stats >= 4) & (za > low) & (za < top + 1.5)
        Q = xy(idx[rr], W)
        Z = za[rr]
        j = view[rr]
        g = np.abs(Z - plane_z(Q, model))
        e0 = abs(Z - top)
        H = [
            (i, np.median(e0[j == i]), np.median(g[j == i]))
            for i, num in Counter(j).items()
            if num >= 12
        ]
        rec["camera_replay"] = H
        reasons = []
        criteria = [
            (
                best == "gable"
                and model.get("pitch", 0) > 0.155
                or best == "shed"
                and 0.09 < np.linalg.norm(model["slope"]) < 0.55,
                "unresolved gradient",
            ),
            (min(e) >= base + 1.60 and max(e) < top + 1.5, "clearance"),
            (target[0] <= 0.125 and target[1] <= 0.30, "holdout fit"),
            (
                target[0] <= ref[0] - 0.075
                and target[0] <= 0.73 * offset[0]
                and target[1] <= ref[1] - 0.07,
                "gain",
            ),
            (
                len(H) >= 5 and sum(v > u + 0.035 for _, v, u in H) >= 0.7 * len(H),
                "depth agreement",
            ),
            (recs[k]["behind_m"] < 0.6, "wall conflict"),
            (coverage > 0.52, "coverage"),
        ]
        for ok, reason in criteria:
            if not ok:
                reasons.append(reason)
        rec["accepted"] = not reasons
        rec["screen"] = reasons
        data0[k + "_U"] = U
        data0[k + "_test"] = ii
        if q["top"] - q["bottom"] < 6.4 or rec["accepted"]:
            print(
                k,
                best,
                "coverage",
                round(coverage, 2),
                "old/new",
                ref.round(2),
                target.round(2),
                len(H),
                reasons,
            )
    print(
        s,
        "alternate roof tested",
        len(data0) // 2,
        "eligible",
        [k for k, r in out.items() if r["accepted"]],
    )
    dump(dest(s) / "roof_trials.json", out)
    np.savez_compressed(dest(s) / "roof_split.npz", **data0)


if __name__ == "__main__":
    tests(site)
