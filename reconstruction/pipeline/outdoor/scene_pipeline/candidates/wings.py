"""Multiple orthogonal hipped wings. Learn from oriented local gradients as in hipset."""

from itertools import combinations, product

import numpy as np
import shapely as sh
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from .panels import Shell
from .planes import axes, cost, local, normalized, rotate, stats, surface
from .topology import need


def normals(U):
    n = min(18, len(U))
    xy = U[:, :2]
    z = U[:, 2]
    _d, ix = cKDTree(xy).query(xy, k=n)
    a = np.concatenate([xy[ix] - xy[:, None], np.ones((*ix.shape, 1))], 2)
    b = z[ix] - z[:, None]
    r = np.linalg.solve(
        a.transpose(0, 2, 1) @ a + np.eye(3) * 1.0e-9, a.transpose(0, 2, 1) @ b[:, :, None]
    ).squeeze(-1)
    residual = np.quantile(abs((a * r[:, None]).sum(-1) - b), 0.85, axis=1)
    return r[:, :2], residual


def train(P, X):
    m, E = normals(X)
    n = len(X)
    mag = np.linalg.norm(m, axis=1)
    keep = (E < 0.108) & (mag > 0.16) & (mag < 0.9)
    need(keep.sum() > 0.35 * n, "weak roof orientation")
    g = m[keep] @ axes(P)
    rot = np.mean(np.exp(4j * np.arctan2(g[:, 1], g[:, 0])))
    need(abs(rot) > 0.44, "scattered bearings")
    T = normalized(P, axes(P) @ rotate(np.angle(rot) / 4))
    u = local(T, X)
    z = X[:, 2]
    mn = m @ T["R"]
    groups = []
    planes = []
    evidence = []
    M = np.c_[u, np.ones(len(u))]
    for a in range(2):
        for sign in (1, -1):
            use = keep & (sign * mn[:, a] > 0.15) & (abs(mn[:, 1 - a]) < 0.11)
            need(use.sum() >= max(13, 0.025 * n), "missing opposite pitch")
            rise = np.median(mn[use, a])
            centers = z[use] - rise * u[use, a]
            step = 0.045
            low = np.min(centers) - 0.5
            high = np.max(centers) + 0.5
            hist = np.histogram(centers, bins=np.arange(low, high, step))[0]
            smooth = gaussian_filter1d(hist.astype(float), 0.09 / step)
            hits = find_peaks(
                smooth, distance=int(0.44 / step), height=max(1.8, 0.008 * use.sum())
            )[0]
            hits = hits[np.argsort(-smooth[hits])[:6]]
            found = []
            for h in hits:
                eq = np.zeros(3)
                eq[a] = rise
                eq[-1] = low + step * (h + 0.5)
                for tol in [0.32, 0.22, 0.15, 0.11]:
                    ids = use & (abs(z - M @ eq) < tol)
                    if sum(ids) < max(12, 0.0065 * n):
                        break
                    eq = np.linalg.lstsq(M[ids], z[ids], rcond=1.0e-7)[0]
                if (
                    sum(ids) < max(12, 0.0065 * n)
                    or abs(eq[1 - a]) > 0.105
                    or not 0.12 < sign * eq[a] < 0.92
                ):
                    continue
                if np.ptp(u[ids], axis=0).min() < 1.0:
                    continue
                if any(np.median(abs(M[ids] @ (planes[j] - eq))) < 0.16 for j in found):
                    continue
                found.append(len(planes))
                planes.append(eq)
                evidence.append(
                    {
                        "axis": a,
                        "sign": sign,
                        "n": int(sum(ids)),
                        "local_rmse": float(np.mean((z[ids] - M[ids] @ eq) ** 2) ** 0.5),
                    }
                )
            need(len(found), "no planar patch on one side")
            groups.append(found)
    return T, np.array(planes), groups, evidence


def learn(P, X):
    T, m, groups, support = train(P, X)
    N = len(X)
    pos = local(T, X)
    A = surface(m, pos)
    z = X[:, 2]
    pool = []
    for group in product(*groups):
        h = A[:, group].min(1)
        # A wing that would bury observed low points cannot be removed by later wings.
        gap = h - z
        seen = abs(gap) < 0.17
        if seen.sum() < max(30, 0.025 * N):
            continue
        if (gap > 0.34).sum() > 0.22 * seen.sum():
            continue
        # Store plane IDs only. Keeping one dense height vector per hypothesis
        # multiplies point-cloud memory by the entire Cartesian product.
        pool.append(list(group))
    need(pool, "no wing candidates")

    def loss(t):
        a = np.minimum(abs(t - z), 0.75)
        return np.sum(a + 0.8 * np.maximum(0.0, np.minimum(0.7, t - z - 0.12)))

    Z = np.full(len(X), z.min() - 2.0)
    wings = []
    for _ in range(10):
        if not pool:
            break
        j = min(range(len(pool)), key=lambda k, Z=Z: loss(np.maximum(Z, A[:, pool[k]].min(1))))
        g = pool.pop(j)
        next_z = np.maximum(Z, A[:, g].min(1))
        if loss(Z) - loss(next_z) < max(4.0, 0.005 * N):
            break
        Z = next_z
        wings.append(g)
    need(wings, "no reducing components")
    for i in reversed(range(len(wings))):
        keep = wings[:i] + wings[i + 1 :]
        if len(keep) > 0:
            x = np.stack([A[:, a].min(1) for a in keep]).max(0)
            if loss(x) - loss(Z) < max(3.0, 0.004 * N):
                Z = x
                wings = keep
    active = np.unique(wings)
    H = np.array([A[:, g].min(1) for g in wings]).T
    observed = [int(((H.argmax(1) == j) & (abs(z - Z) < 0.2)).sum()) for j in range(len(wings))]
    # Convert local equations to the scene's measured XY coordinates.
    M = m.copy()
    M[:, :2] = m[:, :2] @ T["R"].T
    M[:, 2] -= m[:, :2] @ T["lo"]
    result = {
        "kind": "compound_hip",
        "T": T,
        "planes": M[active],
        "wings": np.searchsorted(active, wings),
        "wing_support": observed,
        "plane_support": [support[j] for j in active],
        "parts": [],
        "optional": [],
        "levels": [],
        "center": np.array(T["extent"]) * 0.5,
        "source": "inferred",
        "fit": stats(Z - z),
        "bearing_confidence": "paired pitches fitted on neighbouring spatial samples",
    }
    return result


def all_z(R, xy):
    h = surface(R["planes"], xy)
    return np.column_stack([h[:, a].min(1) for a in R["wings"]])


def predict(R, xy):
    return all_z(R, xy).max(1)


def labels(R, xy):
    h = surface(R["planes"], xy)
    idx = np.column_stack([np.array(a)[h[:, a].argmin(1)] for a in R["wings"]])
    g = h[np.arange(len(xy))[:, None], idx].argmax(1)
    return idx[np.arange(len(xy)), g]


def _seams(hull, equations):
    """Clip the analytical plane arrangement to the eave's enclosing disc."""
    center = np.asarray(hull.centroid.coords[0])
    radius = float(np.linalg.norm(np.ptp(sh.get_coordinates(hull), axis=0)))
    for left, right in combinations(equations, 2):
        a, b, c = left - right
        length = np.hypot(a, b)
        if length == 0:
            continue
        n = np.array([a, b]) / length
        offset = center @ n + c / length
        if abs(offset) < radius:
            point = center - offset * n
            d = radius * np.array([-n[1], n[0]])
            yield sh.LineString([point - d, point + d])


def supported(hull, x, plain):
    """Apply localroof.select before tessellating only the exposed plane regions."""
    from .planes import predict as plain_height

    spec = learn(hull, x)
    need(len(spec["wings"]) > 1, "single supported wing")
    need(min(spec["wing_support"]) >= 15, "unsupported wing")
    need(
        cost(predict(spec, x) - x[:, 2]) + 0.005 < cost(plain_height(plain, x) - x[:, 2]),
        "no supported wing improvement",
    )
    return spec


def compound(hull, spec):
    arrangement = sh.node(sh.MultiLineString([hull.exterior, *_seams(hull, spec["planes"])]))
    cells = sh.get_parts(sh.polygonize(sh.get_parts(arrangement)))
    centers = sh.get_coordinates(sh.point_on_surface(cells))
    inside = sh.contains_xy(hull, *centers.T)
    members = labels(spec, centers[inside])
    # Dissolve intersections hidden underneath the winning wing.
    shell = Shell()
    regions = [sh.union_all(cells[inside][members == i]) for i in np.unique(members)]
    for i, region in enumerate(_shared_knots(hull, regions)):
        shell.face(region, lambda p: predict(spec, p), i)
    return shell, spec


def _shared_knots(hull, regions):
    """Unify roundoff-split triple points without moving registered eave corners."""
    from scipy.sparse.csgraph import connected_components

    coords = sh.get_coordinates(regions)
    points, inverse = np.unique(coords, axis=0, return_inverse=True)
    tree = cKDTree(points)
    # Same 0.25 mm coincidence scale as meshcraft.snap_roof, only on the new roof.
    near = tree.sparse_distance_matrix(tree, 0.00025, output_type="coo_matrix")
    _, labels = connected_components(near, directed=False)
    anchors = set(map(tuple, sh.get_coordinates(hull)))
    outside = sh.intersects(hull.exterior, sh.points(points))
    for group in np.flatnonzero(np.bincount(labels) > 1):
        idx = np.flatnonzero(labels == group)
        fixed = [i for i in idx if tuple(points[i]) in anchors]
        need(len(fixed) < 2, "ambiguous shared eave knots")
        first = fixed[0] if fixed else idx[np.argmax(outside[idx])]
        need(
            np.linalg.norm(points[idx] - points[first], axis=1).max() <= 0.00025,
            "chained junctions",
        )
        points[idx] = points[first]
    result = sh.remove_repeated_points(sh.set_coordinates(regions, points[inverse.reshape(-1)]))
    need(sh.is_valid(result).all(), "invalid wing partition")
    need(np.isclose(sh.area(result).sum(), hull.area), "incomplete wing coverage")
    return result
