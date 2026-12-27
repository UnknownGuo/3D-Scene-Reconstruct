"""Product pieces and constrained. Keep the LoD1 topology unless relief requires a union."""

from collections import defaultdict

import numpy as np
import shapely as sh
from scipy.linalg import null_space
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .topology import need, normal, solid


def compact(v, f):
    ii, idx = np.unique(f, return_inverse=True)
    return v[ii], idx.reshape(f.shape).astype("i4")


def mesh(m):
    z = m.to_mesh64()
    return compact(
        np.asarray(z.vert_properties)[:, :3].copy(), np.asarray(z.tri_verts, dtype="i4").copy()
    )


def robust_offset(y):
    need(len(y), "no heights")
    # Half-overlapped histogram, fixed 20 cm modal band.
    q = np.rint(10 * y).astype("i")
    k, _n = np.unique(q, return_counts=True)
    b = np.bincount(q - k.min(), minlength=1)
    z = (k.min() + np.argmax(np.convolve(b, [1.0, 2.0, 1.0], "full")) - 1) * 0.1
    a = abs(y - z) < 0.20
    return float(np.median(y[a])), a


def plates(c):
    q = c["q"]
    f = q["f"]
    v = q["v"]
    y = v.copy()
    G = q["groups"]
    X = c["X"]
    h = c["h"]
    face = c["face"]
    m = c["masks"]["roof"]
    n = normal(v, f)
    mask = n[:, 2] > 0.965 * np.linalg.norm(n, axis=1)
    members = G[face]
    tags = np.unique(G[mask])
    changes = []
    moves = defaultdict(list)
    locks = set()
    # Shared top edges stay shared. A lower patch is never extended across another roof.
    for gid in tags:
        ff = f[G == gid]
        a = 0.5 * n[G == gid, 2].sum()
        z = np.unique(ff)
        vals = v[z, 2]
        if a < 3.0 or np.ptp(vals) > 0.03:
            locks.update(z)
            continue
        inside = (members == gid) & m & (abs(X[:, 2] - h) < 3.5)
        ix = np.flatnonzero(inside)
        if len(ix) < 18:
            locks.update(z)
            continue
        delta = X[ix, 2] - h[ix]
        dz, ok = robust_offset(delta)
        if ok.sum() < max(14, 0.38 * len(ix)) or abs(dz) < 0.012:
            locks.update(z)
            continue
        xx = X[ix[ok], :2]
        foot = sh.convex_hull(sh.multipoints(xx))
        if foot.area < 0.12 * a:
            locks.update(z)
            continue
        xy0 = xx.mean(0)
        slope = np.zeros(2)
        if ok.sum() >= 48 and foot.area > 0.40 * a:
            A = np.c_[xx - xy0, np.ones(ok.sum())]
            p = least_squares(
                lambda p, A=A, target=delta[ok]: A @ p - target,
                [0.0, 0.0, dz],
                loss="soft_l1",
                f_scale=0.04,
            ).x
            if np.linalg.norm(p[:2]) < 0.12 and np.median(
                abs(A @ p - delta[ok])
            ) < 0.75 * np.median(abs(delta[ok] - dz)):
                slope = p[:2]
                dz = p[2]
        d = dz + (v[z, :2] - xy0) @ slope
        tag = len(changes)
        changes.append(
            {
                "id": int(gid),
                "dz": dz,
                "slope": slope,
                "origin_xy": xy0,
                "area": a,
                "points": len(ix),
                "support": int(ok.sum()),
                "hull": foot.area,
            }
        )
        for u, t in zip(z, d):
            moves[u].append((t, tag))
    # Incompatible shifts at a shared vertex cannot be projected independently.
    by_gid = {ch["id"]: i for i, ch in enumerate(changes)}
    for gid in np.unique(G[n[:, 2] > 0.12 * np.linalg.norm(n, axis=1)]):
        if gid not in by_gid:
            locks.update(np.unique(f[G == gid]))
    stop = set()
    for u, items in moves.items():
        if u in locks or np.ptp([x[0] for x in items]) > 0.0001:
            stop.update(i for d, i in items)
    while True:
        old = len(stop)
        for items in moves.values():
            indices = {i for d, i in items}
            if indices.intersection(stop):
                stop.update(indices)
        if old == len(stop):
            break
    for u, items in moves.items():
        if items[0][1] not in stop:
            y[u, 2] += np.mean([x[0] for x in items])
    valid = [x for i, x in enumerate(changes) if i not in stop]
    need(valid, "no supported independent plate adjustment")
    spec = {
        "kind": "measured_plate_levels",
        "levels": valid,
        "blocked": len(stop),
        "base_identity": True,
    }
    return y, f, spec


def planar_units(q):
    v, f, G = q["v"], q["f"], q["groups"]
    z = normal(v, f)
    nz = z[:, 2] / np.linalg.norm(z, axis=1)
    for k, g in q["meta"]["group_names"].items():
        if not g.startswith("roof"):
            continue
        idx = np.flatnonzero(G == int(k))
        ff = f[idx]
        vv = np.unique(ff)
        xyz = v[vv]
        H = np.c_[xyz[:, :2], np.ones(len(xyz))]
        beta = np.linalg.lstsq(H, xyz[:, 2], rcond=None)[0]
        yield {
            "tag": int(k),
            "area": 0.5 * z[idx, 2].sum(),
            "v": vv,
            "f": ff,
            "nz": float(nz[idx].mean()),
            "p": beta,
            "dev": np.max(abs(H @ beta - xyz[:, 2])),
        }


def refit(c):
    q = c["q"]
    v, f, G = q["v"], q["f"], q["groups"]
    X = c["X"]
    H = c["h"]
    parents = G[c["face"]]
    eligible = c["masks"]["roof"]
    origin = np.mean(v[:, :2], axis=0)
    A = np.c_[X[:, :2] - origin, np.ones(len(X))]
    V = np.c_[v[:, :2] - origin, np.ones(len(v))]
    blocks = []
    group = defaultdict(list)
    locks = set()
    for u in planar_units(q):
        k = u["tag"]
        j = len(blocks)
        m = eligible & (parents == k) & (abs(X[:, 2] - H) < 2.5)
        idx = np.flatnonzero(m)
        if (
            u["dev"] > 0.0008
            or u["nz"] < 0.60
            or u["area"] < 1.8
            or len(idx) < 16
            or sh.convex_hull(sh.multipoints(X[idx, :2])).area < 0.15 * u["area"]
        ):
            locks.update(u["v"])
            continue
        # Each participating segment is a plane. Work with elevation differences to
        # preserve all measured intersections, including T-junctions, to roundoff.
        p = A[idx]
        y = X[idx, 2] - H[idx]
        for l in u["v"]:
            group[l].append(j)
        blocks.append((u, p, y))
    N = 3 * len(blocks)
    need(N and N <= 180, "no coherent planar units or unsupported tessellation")
    conditions = []
    for i, ls in group.items():
        front = ls[0]
        for j in ls[1:] + ([-1] if i in locks else []):
            r = np.zeros(N)
            r[3 * front : 3 * front + 3] = V[i]
            if j >= 0:
                r[3 * j : 3 * j + 3] = -V[i]
            conditions.append(r)
    basis = null_space(np.array(conditions), rcond=2.0e-5) if conditions else np.eye(N)
    need(basis.shape[1], "fully constrained")
    beta = np.zeros(N)
    for step in range(9):
        Q = np.zeros((N, N))
        rhs = np.zeros(N)
        for i, (u, Xi, yi) in enumerate(blocks):
            sl = slice(3 * i, 3 * i + 3)
            w = 1.0 / np.maximum(1.0, abs(Xi @ beta[sl] - yi) / 0.10)
            # Uncertain extremities stay near the old plane. This is a prior, not another sample.
            anchors = V[u["v"]]
            Q[sl, sl] = Xi.T @ (w[:, None] * Xi) + anchors.T @ anchors * min(
                1.0, 0.035 * len(Xi) / len(anchors)
            )
            rhs[sl] = Xi.T @ (w * yi)
        beta = basis @ np.linalg.lstsq(basis.T @ Q @ basis, basis.T @ rhs, rcond=None)[0]
    delta = np.zeros(len(v))
    for i, ls in group.items():
        estimates = [V[i] @ beta[3 * j : 3 * j + 3] for j in ls]
        need(np.ptp(estimates) < 0.0001, "intersection divergence")
        if i in locks:
            need(abs(estimates[0]) < 0.0001, "locked intersection")
        else:
            delta[i] = np.mean(estimates)
    # Preserve positive separations at vertical intervals and nonzero upper lids.
    ix = np.lexsort((v[:, 2], v[:, 1], v[:, 0]))
    a, b = ix[:-1], ix[1:]
    dz = v[b, 2] - v[a, 2]
    speed = delta[a] - delta[b]
    m = ((v[a, :2] == v[b, :2]).all(1)) & (dz > 0.0) & (speed > 0.0)
    alpha = min(1.0, float(np.min(0.86 * dz[m] / speed[m]))) if m.any() else 1.0
    need(
        alpha > 0.02 and max(abs(delta * alpha)) > 0.008, "negligible/unsupported joint adjustment"
    )
    y = v.copy()
    y[:, 2] += alpha * delta
    spec = {
        "kind": "common_vertex_planes",
        "unknowns": N,
        "unconstrained_dof": basis.shape[1],
        "safety_scale": alpha,
        "origin": origin,
        "max_displacement": np.max(abs(delta * alpha)),
        "fits": [
            {
                "group": u["tag"],
                "n": len(y0),
                "original_plane": u["p"],
                "correction": beta[3 * i : 3 * i + 3] * alpha,
                "area": u["area"],
            }
            for i, (u, Xi, y0) in enumerate(blocks)
        ],
    }
    return y, f, spec


def section(geom):
    import manifold3d as mf

    poly = sh.orient_polygons(geom)
    rings = []
    for part in sh.get_parts(poly):
        if part.geom_type != "Polygon" or part.area < 0.0001:
            continue
        rings.extend([np.array(edge.coords[:-1]) for edge in (part.exterior, *part.interiors)])
    need(rings, "empty prism")
    return mf.CrossSection(rings)


def relief(c):
    import manifold3d as mf

    q = c["q"]
    v, f, G = q["v"], q["f"], q["groups"]
    X = c["X"]
    H = c["h"]
    parent = G[c["face"]]
    masks = c["masks"]
    mods = []
    plates = solid(v, f)
    steps = []
    for u in planar_units(q):
        k = u["tag"]
        if u["dev"] > 0.0005 or u["nz"] < 0.999995 or u["area"] < 35 or np.ptp(v[u["v"], 2]) > 0.02:
            continue
        idx = np.flatnonzero(
            masks["roof_with_cues"]
            & (parent == k)
            & (abs(X[:, 2] - H) < 4.0)
            & (abs(c["N"][:, 2]) > 0.84)
        )
        if len(idx) < 45:
            continue
        P = sh.union_all(sh.polygons(v[u["f"], :2]))
        if not P.is_valid or P.geom_type != "Polygon":
            continue
        center = X[idx]
        d = sh.distance(sh.points(center[:, :2]), P.boundary)
        z0 = float(np.median(v[u["v"], 2]))
        inner = d > 1.0
        diff = center[:, 2] - z0
        if inner.sum() < 25:
            continue
        bins = np.rint(diff[inner] / 0.10).astype("i")
        t0 = np.argmax(np.bincount(bins - bins.min())) + bins.min()
        bright = abs(diff - 0.10 * t0) < 0.17
        dz = float(np.median(diff[inner & bright]))
        high = (abs(diff) < 0.22) & (d < 1.25)
        if dz < -0.42 and high.sum() >= 14 and (bright & inner).sum() > 0.37 * inner.sum():
            # A lower interior and an independently supported high rim are both necessary.
            a = center[high, :2]
            hull = sh.convex_hull(sh.multipoints(a))
            if hull.area > 0.26 * P.area:
                b = float(np.clip(np.quantile(d[high], 0.72), 0.18, 0.95))
                if np.sum(bright & (d < b)) < 0.6 * high.sum():
                    field = P.buffer(-b, join_style="mitre", mitre_limit=2.0)
                    if not field.is_empty and field.area > 0.30 * P.area:
                        negative = mf.Manifold.extrude(section(field), -dz + 0.05).translate(
                            (0, 0, z0 + dz)
                        )
                        mods.append(negative)
                        steps.append(
                            {
                                "kind": "parapet",
                                "group": k,
                                "top": z0,
                                "lower": z0 + dz,
                                "offset_m": b,
                                "upper_n": int(high.sum()),
                                "lower_n": int((bright & inner).sum()),
                                "rim_hull_m2": hull.area,
                                "inset": sh.to_geojson(field),
                            }
                        )
        if not -0.32 < dz < 0.32:
            continue
        base_inside = (diff > 0.70) & (diff < 3.9) & (d > 0.40)
        if base_inside.sum() < 28:
            continue
        Y = center[base_inside]
        tr = cKDTree(Y)
        graph = tr.sparse_distance_matrix(tr, 0.65, output_type="coo_matrix")
        n, g = connected_components(graph, directed=False)
        for j in range(n):
            A = Y[g == j]
            if len(A) < 28:
                continue
            cap = float(np.median(A[:, 2]))
            if np.quantile(abs(A[:, 2] - cap), 0.90) > 0.18:
                continue
            rect = sh.minimum_rotated_rectangle(sh.multipoints(A[:, :2]))
            if rect.area < 3.0 or rect.area > 0.32 * P.area or not P.contains(rect):
                continue
            lengths = np.linalg.norm(np.diff(np.asarray(rect.exterior.coords), axis=0), axis=1)
            if lengths.min() < 1.15 or lengths.max() > 5.0 * lengths.min():
                continue
            hull = sh.convex_hull(sh.multipoints(A[:, :2]))
            actual = sh.contains_xy(rect, *center[:, :2].T)
            if hull.area < 0.72 * rect.area or np.sum(
                actual & (abs(center[:, 2] - cap) < 0.22)
            ) < 0.80 * np.sum(actual):
                continue
            # No extension beyond measured horizontal support bounds.
            prism = mf.Manifold.extrude(section(rect), cap - z0 + 0.04).translate((0, 0, z0 - 0.04))
            plates = plates + prism
            steps.append(
                {
                    "kind": "roof_house",
                    "group": k,
                    "top": cap,
                    "base": z0,
                    "n": len(A),
                    "extent": sh.to_geojson(rect),
                    "support_m2": hull.area,
                }
            )
    need(steps, "no coherent raised or recessed secondary structure")
    if mods:
        plates = plates - mf.Manifold.batch_boolean(mods, mf.OpType.Add)
    clean = plates.simplify(0.00012)
    need(clean.status() == mf.Error.NoError, "step topology")
    y, g = mesh(clean)
    spec = {"kind": "measured_structures", "interventions": steps, "merge_tolerance_m": 0.00012}
    return y, g, spec
