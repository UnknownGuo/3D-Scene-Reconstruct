"""Bounded analytic roof branches from caps_local.py and the replay.sh trial list.

Use only the fixed modeling support for measured clauses. Preserve variants use
the original shell as a *prior* for unmeasured recesses. The original lower
structure and the full eave ring are immutable for every route.
"""

from copy import deepcopy

import numpy as np
import shapely as sh
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .adjustments import compact
from .lattice import (
    collapse,
    exposure,
    lower_wall,
    partition,
    prepare_data,
    sample_planes,
    surface,
)
from .panels import Shell
from .topology import need, normal, project_roof

MODES = (
    "local",
    "seat",
    "complete",
    "carve",
    "edge",
    "edge_full",
    "edge_local",
    "preserve_edge",
    "preserve_complete",
    "preserve_seat",
)


def local_proposals(X, Y, noise):
    # Detect physical opportunities before testing any actual depth rays. Require coherent
    # horizontal support, not just a collection of isolated object points.
    r = X[:, 2] - Y
    gap = max(0.17, noise * 2.7)
    out = []
    for sign in [-1.0, 1.0]:
        sel = np.flatnonzero(sign * r > gap)
        if len(sel) < 10:
            continue
        idx = cKDTree(X[sel])
        graph = idx.sparse_distance_matrix(idx, 0.78, output_type="coo_matrix")
        _n, lab = connected_components(graph, directed=False)
        for j in np.argsort(-np.bincount(lab))[:14]:
            if np.count_nonzero(lab == j) < 12:
                break
            indices = sel[lab == j]
            cluster = X[indices]
            center = cluster.mean(0)
            xy = cluster[:, :2]
            hull = sh.convex_hull(sh.multipoints(xy))
            area = hull.area
            if area < 0.25:
                continue
            rect = sh.minimum_rotated_rectangle(hull)
            P = np.array(rect.exterior.coords[:-1])
            E = np.linalg.norm(np.diff(P, axis=0), axis=1)
            need(E.min() > 0, "footprint")
            if E.min() < 0.26 or area < 0.18 * rect.area:
                continue
            rel = xy - center[:2]
            A = np.c_[rel, np.ones(len(xy))]
            coef = np.linalg.lstsq(A, cluster[:, 2], rcond=None)[0]
            cap = least_squares(
                lambda p, A=A, cluster=cluster: A @ p - cluster[:, 2],
                coef,
                loss="soft_l1",
                f_scale=0.075,
            )
            err = abs(cap.fun)
            if np.median(err) > 0.19:
                continue
            g = cap.x
            g[2] -= center[:2] @ g[:2]
            if np.linalg.norm(g[:2]) > 1.65:
                continue
            support = np.flatnonzero(err < max(0.16, noise * 2))
            if len(support) < 10 or len(support) < 0.4 * len(cluster):
                continue
            # Clip the bounded panel against the enclosing reference field using inclined side returns.
            # Setback and slope are geometric assumptions, recorded independently of measured height support.
            sides = sh.get_coordinates(sh.orient_polygons(rect))[:-1]
            d = sides.copy()
            dirs = np.roll(d, -1, axis=0) - d
            outwards = np.column_stack((dirs[:, 1], -dirs[:, 0]))
            outwards /= np.linalg.norm(outwards, axis=1, keepdims=True)
            height = np.median(abs(r[indices]))
            grade = float(np.clip(height / 0.55, 0.50, 1.60))
            d0 = -np.sum(outwards * d, axis=1) + 0.08
            ramp = np.c_[outwards, d0]
            bound = g - sign * grade * ramp
            planes = np.vstack([g, bound])
            height_field = X[:, :2] @ planes[:, :2].T + planes[:, 2]
            H = height_field.min(1) if sign > 0 else height_field.max(1)
            active = (H - Y) * sign > 0.025
            if active.sum() < 10:
                continue
            penalty0 = np.minimum(1.0, abs(r)) + 0.5 * np.maximum(0.0, np.minimum(0.8, -r - 0.15))
            excess = H - X[:, 2]
            penalty1 = np.minimum(1.0, abs(excess)) + 0.5 * np.maximum(
                0.0, np.minimum(0.8, excess - 0.15)
            )
            benefit = np.sum((penalty0 - penalty1)[active])
            if benefit < max(1.25, 0.05 * active.sum()):
                continue
            if np.count_nonzero((abs(excess) < abs(r)) & active) < 0.57 * active.sum():
                continue
            out.append(
                (
                    H,
                    {
                        "sign": int(sign),
                        "planes": planes,
                        "support": len(support),
                        "measured_n": len(indices),
                        "basis": "measured center plane + inferred bounded intersecting planar returns",
                        "grade": grade,
                        "area_m2": area,
                        "median_error": float(np.median(err)),
                        "effect_count": int(active.sum()),
                        "gain": benefit,
                    },
                )
            )
    return out


def choose_fields(X, Y, noise):
    proposals = local_proposals(X, Y, noise)
    out = []
    for H, cue in sorted(proposals, key=lambda v: -v[1]["gain"]):
        s = cue["sign"]
        sel = (H - Y) * s > 0.025
        if len(out) >= 9:
            break
        if sel.sum() < 8:
            continue
        dif = abs(X[sel, 2] - H[sel]) - abs(X[sel, 2] - Y[sel])
        if dif.mean() > -0.035 or np.mean(dif > 0) > 0.45:
            continue
        out.append(cue)
        Y = np.where(sel, H, Y)
    return out


def halfplane(c, r, a):
    length = np.linalg.norm(a[:2])
    if length < 1.0e-10:
        return sh.box(*(np.r_[c - r, c + r])) if a[2] < 0 else sh.Polygon()
    n = a[:2] / length
    phi = np.dot(c, n) + a[2] / length
    if phi > r:
        return sh.Polygon()
    if phi < -r:
        return sh.box(*np.r_[c - r, c + r])
    u = c - phi * n
    t = np.array([-n[1], n[0]]) * r
    return sh.Polygon([u + t, u - t, u - t - 2.0 * r * n, u + t - 2.0 * r * n])


def overlay(P, spec, extra, reference, locked_ring):
    planes = list(np.asarray(spec["planes"]))
    original = len(planes)
    wings = spec["wings"]
    v, f = reference
    ids = surface(np.asarray(planes), wings, v[f].mean(1), True)
    layers = {j: sh.union_all(sh.polygons(v[f[ids == j], :2])) for j in np.unique(ids)}
    limits = np.array(P.bounds).reshape(2, 2)
    center = limits.mean(0)
    radius = 2.0 * np.linalg.norm(np.ptp(limits, axis=0))
    stack = []
    for item in extra:
        coeff = item["planes"]
        k = len(planes)
        sign = item["sign"]
        stack.append((sign, list(range(k, k + len(coeff)))))
        newer = {}
        base_layers = list(layers.keys())
        for zidx, a in enumerate(coeff):
            # Positive relief is the lesser envelope of its center plane and all returns.
            poly = P
            for m, b in enumerate(coeff):
                if zidx != m:
                    poly = poly.intersection(halfplane(center, radius, sign * (a - b)))
                if poly.is_empty:
                    break
            if poly.is_empty:
                continue
            picked = []
            for j in base_layers:
                prior = layers[j]
                if prior.is_empty or not prior.intersects(poly):
                    continue
                trim = halfplane(center, radius, sign * (planes[j] - a))
                patch = poly.intersection(trim)
                if patch.is_empty:
                    continue
                region = prior.intersection(patch)
                if region.area < 1.0e-6:
                    continue
                picked.append(region)
                layers[j] = prior.difference(patch)
            if picked:
                newer[k + zidx] = sh.union_all(picked)
        layers.update(newer)
        planes.extend(coeff)
    planes = np.array(planes)
    # Rebuild one welded line arrangement. Quantize and simplify on shared boundaries only.
    margins = sh.union_all(
        [
            g.boundary
            for x in layers.values()
            for g in sh.get_parts(x)
            if g.geom_type == "Polygon" and g.area > 0.00001
        ],
        grid_size=0.00012,
    )
    simplify = sh.simplify(sh.get_parts(sh.line_merge(margins)), 0.00020)
    cells = sh.get_parts(
        sh.polygonize(sh.get_parts(sh.node(sh.MultiLineString(simplify.tolist()))))
    )
    cells = cells[sh.contains(P, sh.point_on_surface(cells)) & (sh.area(cells) > 1.0e-8)]
    need(
        abs(sum(a.area for a in cells) - P.area) < max(0.015, P.area * 0.0002), "incomplete overlay"
    )

    def hh(X):
        h = surface(planes[:original], wings, X)
        for sign, cols in stack:
            ps = planes[cols]
            c = X[:, :2] @ ps[:, :2].T + ps[:, 2]
            h = np.maximum(h, c.min(1)) if sign > 0 else np.minimum(h, c.max(1))
        return h

    S = Shell()
    for j, polygon in enumerate(cells):
        # Use meshcraft.snap_roof precision to restore the registered anchors,
        # including collinear vertices removed by the shared simplification.
        cell = sh.snap(polygon, locked_ring, 0.00025)
        need(cell.is_valid and not cell.is_empty, "invalid eave after snapping")
        S.face(cell, hh, j)
    w, g, _t = S.make()
    w, g = collapse(w, g, 0.00035)
    n = normal(w, g)
    need((n[:, 2] >= -1.0e-10).all(), "folded local branch")
    w, g = compact(w, g[n[:, 2] > 1.0e-10])
    spec.update(
        local_clauses=extra,
        panels=len(cells),
        plane_count_total=len(planes),
        arrangement_precision_m=0.00012,
    )
    return w, g


def supported_adjust(X, N, Y, P, noise, both=True):
    # Distinct surface regions may join at a valley/drop instead of a convex plane minimum.
    # Build a separate bounded roof intervention only for a measured contiguous cluster.
    err = X[:, 2] - Y
    triggers = []
    gap = max(0.16, noise * 2.20)
    for sign in [-1.0, 1.0] if both else [-1.0]:
        ids = np.flatnonzero(err * sign > gap)
        if len(ids) < 8:
            continue
        tree = cKDTree(X[ids])
        _n, lab = connected_components(
            tree.sparse_distance_matrix(tree, 0.72, output_type="coo_matrix"), directed=False
        )
        for j in np.argsort(-np.bincount(lab))[:16]:
            pick = ids[lab == j]
            xx = X[pick]
            nn = N[pick]
            if len(xx) < 8:
                break
            xy = xx[:, :2]
            hull = sh.convex_hull(sh.multipoints(xy))
            if hull.area < 0.10:
                continue
            count = len(xx)
            planes = []
            if len(xx) >= 36:
                try:
                    pp, _num = sample_planes(xx, nn, maxplanes=5)
                except ValueError as exc:
                    if str(exc) not in ("no tangent seed", "no planes"):
                        raise
                    pp = np.empty((0, 3))
                if len(pp):
                    H = xx[:, :2] @ pp[:, :2].T + pp[:, 2]
                    for j, a in enumerate(pp):
                        mask = abs(H[:, j] - xx[:, 2]) < 0.13
                        if mask.sum() >= max(0.22 * len(xx), 12):
                            planes.append((a, mask))
                    if len(pp) >= 2:
                        vals = H.min(1) if sign > 0 else H.max(1)
                        if np.mean(abs(vals - xx[:, 2]) < 0.14) > 0.80:
                            planes = [(pp, np.ones(len(xx), bool))]
            if not planes:
                A = np.c_[xy, np.ones(len(xy))]
                p = np.linalg.lstsq(A, xx[:, 2], rcond=None)[0]
                a = least_squares(
                    lambda h, A=A, xx=xx: A @ h - xx[:, 2], p, loss="soft_l1", f_scale=0.07
                )
                fit = abs(a.fun) < 0.17
                if fit.sum() >= max(7, 0.48 * len(xx)):
                    planes.append((a.x, fit))
            for p, hits in planes:
                A = np.atleast_2d(p)
                pts = xy[hits]
                if np.max(np.linalg.norm(A[:, :2], axis=1)) > 1.6:
                    continue
                region = sh.convex_hull(sh.multipoints(pts))
                rect = sh.minimum_rotated_rectangle(region)
                if region.area < 0.09 or region.area < rect.area * 0.23:
                    continue
                # Preserve broad non-rectangular roof units. Fine support tracing is avoided.
                grown = region.buffer(0.25, join_style="mitre", mitre_limit=2.0).simplify(
                    max(0.16, np.sqrt(region.area) * 0.045)
                )
                if len(grown.exterior.coords) > 10:
                    grown = rect.buffer(0.20, join_style="mitre")
                sides = sh.get_coordinates(sh.orient_polygons(grown))[:-1]
                dirs = np.roll(sides, -1, axis=0) - sides
                outwards = np.column_stack((dirs[:, 1], -dirs[:, 0]))
                outwards /= np.linalg.norm(outwards, axis=1, keepdims=True)
                height = float(np.median(abs(err[pick[hits]])))
                pitch = float(np.clip(height / 0.32, 0.75, 2.0))
                # A facet at a silhouette can extend towards the measured eave but not into
                # the opposite side of the roof; the exterior edge is fixed throughout.
                midpoint = (sides + np.roll(sides, -1, axis=0)) * 0.5
                at_edge = ~sh.contains_xy(P, *(midpoint + 0.60 * outwards).T)
                inset = 0.65 * at_edge
                ramp = np.c_[outwards, -np.sum(outwards * sides, axis=1) - inset]
                level = A.mean(axis=0)
                body = level - sign * pitch * ramp
                total = np.vstack([A, body])
                hh = X[:, :2] @ total[:, :2].T + total[:, 2]
                value = hh.min(1) if sign > 0 else hh.max(1)
                active = (value - Y) * sign > 0.025
                if not active.any():
                    continue
                # A roof patch must reduce the independent, fixed-domain local discrepancy.
                dif = abs(value[active] - X[active, 2]) - abs(err[active])
                if dif.mean() > -0.026 or (dif < 0).mean() < 0.51:
                    continue
                spread = np.quantile(abs(value[pick[hits]] - X[pick[hits], 2]), 0.50)
                if spread > 0.21:
                    continue
                triggers.append(
                    (
                        value,
                        {
                            "sign": int(sign),
                            "planes": total,
                            "support": int(hits.sum()),
                            "observed_planes": len(A),
                            "measured_n": count,
                            "basis": "supported planar regions; less constrained buried returns and extrapolation to old eave are inferred",
                            "grade": pitch,
                            "area_m2": region.area,
                            "median_error": spread,
                            "effect_count": int(active.sum()),
                            "gain": -dif.sum(),
                        },
                    )
                )
    actions = []
    for H, c in sorted(triggers, key=lambda a: -a[1]["gain"]):
        if len(actions) >= 8:
            break
        m = (H - Y) * c["sign"] > 0.02
        if m.sum() < 6:
            continue
        diff = abs(H[m] - X[m, 2]) - abs(Y[m] - X[m, 2])
        if diff.mean() > -0.03 or (diff < 0).mean() < 0.50:
            continue
        actions.append(c)
        Y = np.where(m, H, Y)
    return actions


def perimeter_guard(c, P, spec, extra):
    # Measured walls already have a stable upper seam. Avoid inventing a vertical extension
    # when a new, unbounded roof branch reaches the old silhouette. The old skin supplies
    # boundary conditions only; it is not copied as the new surface.
    boundary = sh.segmentize(P.exterior, 0.12)
    ring = sh.get_coordinates(boundary)[:-1]
    normal0 = np.roll(ring, -1, axis=0) - np.roll(ring, 1, axis=0)
    normal0 = normal0 / np.linalg.norm(normal0, axis=1, keepdims=True)
    inside = np.column_stack([-normal0[:, 1], normal0[:, 0]])
    XY = ring + inside * 0.14
    target, _ = project_roof(c["q"], XY)
    z = surface(spec["planes"], spec["wings"], XY)
    for item in extra:
        a = item["planes"]
        h = XY @ a[:, :2].T + a[:, 2]
        z = np.maximum(z, h.min(1)) if item["sign"] > 0 else np.minimum(z, h.max(1))
    good = np.isfinite(target) & (z - target > 0.12)
    if good.sum() < 4:
        return []
    idx = np.flatnonzero(good)
    grp = cKDTree(np.c_[XY[idx], target[idx]])
    _n, g = connected_components(
        grp.sparse_distance_matrix(grp, 0.39, output_type="coo_matrix"), directed=False
    )
    out = []
    X = c["X"][c["masks"]["roof"]]
    old, _ = project_roof(c["q"], X)
    goodfix = np.isfinite(old) & (abs(old - X[:, 2]) < 0.25)
    envelope = surface(spec["planes"], spec["wings"], X)
    for item in extra:
        a = item["planes"]
        h = X[:, :2] @ a[:, :2].T + a[:, 2]
        envelope = (
            np.maximum(envelope, h.min(1)) if item["sign"] > 0 else np.minimum(envelope, h.max(1))
        )
    for j in np.argsort(-np.bincount(g))[:12]:
        i = idx[g == j]
        if len(i) < 4:
            break
        # Never extrapolate one elevation across a corner or a strongly curved eave.
        D = inside[i].mean(0)
        lenD = np.linalg.norm(D)
        if lenD < 0.85:
            continue
        D = D / lenD
        T = np.array([D[1], -D[0]])
        xx = XY[i]
        u = xx @ T
        d = xx @ D
        if np.ptp(d) > 0.42 or np.ptp(u) < 0.35:
            continue
        beta = np.polyfit(u, target[i], 1)
        dev = abs(np.polyval(beta, u) - target[i])
        if np.quantile(dev, 0.8) > 0.22:
            continue
        w = XY[i] + 0.65 * D[None, :]
        hh, _tmp = project_roof(c["q"], w)
        rel = (hh - target[i]) / 0.65
        valid = np.isfinite(rel)
        if valid.sum() < 3:
            continue
        rise = float(np.clip(np.median(rel[valid]) + 0.08, 0.35, 1.85))
        cross = np.median(d)
        along = T * beta[0]
        low = np.r_[along + rise * D, beta[1] - cross * rise]
        flat = np.r_[along, beta[1]]
        a = flat + np.r_[-T, u.min() + 0.05] * 1.8
        b = flat + np.r_[T, -u.max() + 0.05] * 1.8
        anchors = np.array([low, flat, a, b])
        upper = (X[:, :2] @ anchors[:, :2].T + anchors[:, 2]).max(1)
        active = upper < envelope - 0.05
        witness = goodfix & active
        if (
            active.any()
            and np.mean(
                np.minimum(abs(X[active, 2] - upper[active]), 0.8)
                - np.minimum(abs(X[active, 2] - envelope[active]), 0.8)
            )
            > 0.015
        ):
            continue
        # Clear roof hit or an existing low contour continuation is needed, independent of any score.
        accepted = int(np.sum(witness))
        out.append(
            {
                "sign": -1,
                "planes": anchors,
                "measured_n": len(i),
                "support": accepted,
                "basis": "analytic eave from previous roof/body seam; infer inward continuation",
                "grade": rise,
                "length": np.ptp(u),
                "median_error": float(np.median(dev)),
                "effect_count": int(active.sum()),
                "gain": float(np.sum(z[i] - target[i])),
            }
        )
    return out


def reference_shell(c, P, spec, extra):
    # The source shell constrains only the analytic search. Regress supporting planes
    # against extended skin patches, never copy source triangle gradients into the output.
    q = c["q"]
    v, f = q["v"], q["f"]
    n = normal(v, f)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    x0, y0, x1, y1 = P.bounds
    step = 0.19
    # Bound each spatial query without changing the order or spacing of prior samples.
    xs, ys = np.arange(x0 + 0.5 * step, x1, step), np.arange(y0 + 0.5 * step, y1, step)
    samples = []
    for start in range(0, len(xs) * len(ys), 65536):
        j = np.arange(start, min(start + 65536, len(xs) * len(ys)))
        xy = np.c_[xs[j % len(xs)], ys[j // len(xs)]]
        xy = xy[sh.contains_xy(P, *xy.T)]
        z, ids = project_roof(q, xy)
        ok = (ids >= 0) & (n[ids, 2] > 0.30)
        if ok.any():
            samples.append(np.c_[xy[ok], z[ok], n[ids[ok]]])
    if not samples:
        return []
    data = np.concatenate(samples)
    del samples
    X, N = data[:, :3], data[:, 3:]
    Y = surface(spec["planes"], spec["wings"], X)
    for it in extra:
        A = it["planes"]
        hh = X[:, :2] @ A[:, :2].T + A[:, 2]
        Y = np.maximum(Y, hh.min(1)) if it["sign"] > 0 else np.minimum(Y, hh.max(1))
    adjustment = supported_adjust(X, N, Y, P, c["description"]["noise_m"], False)
    # Promote no evidence on the basis of an inferred surface. Report separate nearby measured support.
    m = c["masks"]["roof"]
    U = c["X"][m]
    old, _ = project_roof(q, U)
    for adj in adjustment:
        h = U[:, :2] @ adj["planes"][:, :2].T + adj["planes"][:, 2]
        zz = h.max(1)
        adj["basis"] = "bounded planar fit to the previous shell; unmeasured silhouette is inferred"
        adj["prior_grid"] = step
        adj["support_source"] = "prior, not independent points"
        adj["nearby_direct_hits"] = int(
            np.sum((abs(zz - U[:, 2]) < 0.25) & (abs(old - U[:, 2]) < 0.25))
        )
    return adjustment


def recover(c, mode="local"):
    """Generate one candidate without mutating the cached learned envelope or the baseline."""
    need(mode in MODES, "unsupported bounded roof mode")
    noise = c["description"]["noise_m"]
    need(noise is not None and np.isfinite(noise) and noise >= 0, "missing measured depth noise")
    P = exposure(c)
    spec = c["envelope"].copy()
    if mode != "local":
        base = c["foot"].simplify(0.001)
        if (
            base.geom_type == "Polygon"
            and base.is_valid
            and base.symmetric_difference(P).area < 0.005 * P.area
        ):
            P = sh.orient_polygons(base)
            spec["preserve_foot"] = True
    # The optional cache belongs to one building and its immutable observed envelope.
    # Cache shared estimates, never a verdict or a mode-specific list of adjustments.
    cache = c.get("field_cache", {})
    if "samples" not in cache:
        X, N = prepare_data(c, max_n=20000)
        cache["samples"] = (X, N, surface(np.asarray(spec["planes"]), spec["wings"], X))
    X, N, Y = cache["samples"]
    variant = mode.removeprefix("preserve_")
    if variant in ("local", "seat", "edge_local"):
        if "local" not in cache:
            cache["local"] = choose_fields(X, Y, noise)
        extra = deepcopy(cache["local"])
    elif variant == "edge":
        extra = []
    else:
        both = variant in ("complete", "edge_full")
        if both not in cache:
            cache[both] = supported_adjust(X, N, Y, P, noise, both=both)
        extra = deepcopy(cache[both])
    if mode.startswith("preserve_"):
        steps = reference_shell(c, P, spec, extra)
        need(steps, "no retained seam improvement")
        extra += steps
    if mode.startswith("edge"):
        new = perimeter_guard(c, P, spec, extra)
        need(new, "no supported eave change")
        extra += new
    need(extra, "no supported local branch")
    key = ("partition", P.wkb)
    if key not in cache:
        cache[key] = partition(P, spec)
    v, f = overlay(P, spec, extra, cache[key], c["lid"][0].exterior)
    # No vertical extrusion fallback. Keep the measured wall, overhang and foundation.
    w, g, datum = lower_wall(c, v, f)
    spec.update(
        kind="multi_plane_bounded_branches",
        mode=mode,
        cut_z=datum,
        input_area=P.area,
        lower_source="registered wall and underside",
        noise_m=noise,
    )
    return w, g, spec
