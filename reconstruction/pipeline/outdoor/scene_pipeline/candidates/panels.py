"""Seam-preserving lid and measured shoulder joins adapted from meshcraft and plane_mesh."""

import numpy as np
import shapely as sh

from .topology import need


def weld(t):
    vv, ix = np.unique(
        np.ascontiguousarray(t, dtype="<f8").reshape(-1, 3), axis=0, return_inverse=True
    )
    return vv, ix.reshape(-1, 3).astype("i")


class Shell:
    def __init__(self):
        self.tris = []
        self.codes = []

    def put(self, t, tag):
        t = np.asarray(t, float).reshape(-1, 3, 3)
        self.tris.append(t)
        self.codes.append(np.broadcast_to(tag, (len(t),)))

    def panel(self, a, b, c, d, tag):
        self.put([[a, b, c], [a, c, d]], tag)

    def face(self, q, zfn, tag, reverse=False):
        for s in sh.get_parts(q):
            if s.area < 1.0e-9:
                continue
            tri = sh.get_parts(sh.constrained_delaunay_triangles(s))
            t = sh.get_coordinates(sh.orient_polygons(tri, exterior_cw=reverse)).reshape(-1, 4, 2)[
                :, :3, :
            ]
            z = zfn(t.reshape(-1, 2)).reshape(-1, 3, 1)
            self.put(np.concatenate([t, z], 2), tag)

    def make(self):
        if not self.tris:
            return None
        t = np.concatenate(self.tris)
        v, f = weld(t)
        return v, f, np.concatenate(self.codes).astype("i")


def edges(F):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    _, idx, n = np.unique(np.sort(e, axis=1), axis=0, return_counts=True, return_index=True)
    need(max(n) <= 2, "nonmanifold boundary")
    return e[idx[n == 1]]


def wall_loop(v, f):
    m = edges(f)
    idx = np.unique(m)
    nxt = {int(x): int(y) for y, x in m}
    need(len(nxt) == len(m) == len(idx) > 0, "ambiguous eave")
    ring = [int(idx[0])]
    for _ in range(len(nxt) - 1):
        ring.append(nxt[ring[-1]])
    need(nxt[ring[-1]] == ring[0] and len(set(ring)) == len(nxt), "disconnected wall loop")
    return np.array(ring)


def join_perimeter(s, P, W, zbase):
    # The top ring can have more break points than the immutable lower ring.
    V, F, _ = s.make()
    E = edges(F)
    nxt = {i: j for i, j in E}
    need(len(E) == len(nxt) > 0, "upper loop")
    ring = np.array(P.exterior.coords[:-1])
    # A vertical fascia has upper and lower vertices at the same XY. Only the
    # unpaired boundary is available for sewing, regardless of vertex sort order.
    lookup = {tuple(V[i, :2]): i for i in nxt}
    need(len(lookup) == len(nxt), "stacked vertices on open roof loop")
    anchors = [lookup[tuple(p)] for p in ring]

    def height(x):
        return zbase(x) if callable(zbase) else np.full(len(x), zbase)

    base = np.c_[ring, height(ring)]
    margin = V[:, 2] - height(V[:, :2])
    # The shoulder exists only on the perimeter. Its continuation within the solid
    # is not a surface. Test every boundary vertex including all roof breaks.
    need(
        np.all(margin > 0.03) if not callable(zbase) else np.all(margin[np.unique(E)] > 0.03),
        "eave height",
    )
    visited = set()
    # Breaks in roof slope cannot be bridged by one long diagonal. A second perimeter
    # at constant height isolates every vertical segment before changing vertex count.
    M = V.copy()
    M[:, 2] = height(V[:, :2]) + 0.025
    for a, b in E:
        s.panel(V[b], V[a], M[a], M[b], 900)
    for i, y in enumerate(anchors):
        x = anchors[i - 1]
        # Fan from the preceding wall vertex to the finely segmented top edge.
        while x != y:
            b = nxt[x]
            need(x not in visited, "multiply visited eave")
            visited.add(x)
            s.put([M[b], M[x], base[i - 1]], 900)
            x = b
        s.put([base[i - 1], base[i], M[y]], 900)
    need(len(visited) == len(nxt), "unmatched outside boundary")
    if not P.equals(W):
        s.face(P.difference(W), height, 901, True)


def partition(hull, cuts, height):
    """Triangulate each analytical piece in its own domain, with shared cut vertices."""
    graph = sh.node(sh.MultiLineString([hull.exterior, *cuts]))
    cells = [
        p
        for p in sh.get_parts(sh.polygonize(sh.get_parts(graph)))
        if hull.contains(p.representative_point())
    ]
    need(np.isclose(sum(p.area for p in cells), hull.area), "incomplete roof coverage")
    shell = Shell()
    for index, cell in enumerate(cells):
        shell.face(cell, height, index)
    return shell


def measured_eave(q):
    """Allow a lid replacement only for a single upward cap on vertical walls."""
    from .topology import normal, upward

    v, f = q["v"], q["f"]
    roof = upward(v[f])
    need(roof.any() and (~roof).any(), "no removable upper cap")
    ring = wall_loop(v, f[~roof])
    incident = np.isin(f, ring).any(axis=1) & ~roof
    need(np.all(normal(v, f[incident])[:, 2] == 0), "eave touches a nonvertical face")
    hull = sh.Polygon(v[ring, :2])
    need(hull.is_valid and hull.exterior.is_ccw and hull.area > 0, "invalid cap boundary")
    area = normal(v, f[roof])[:, 2].sum() / 2
    need(np.isclose(area, hull.area), "overlapping or incomplete cap")
    # No upper components, disconnected posts or buried lids may disappear on replacement.
    need(set(edges(f[roof]).ravel()) == set(ring), "cap differs from registered eave")
    return hull, ring, ~roof


def attach(q, shell, hull, ring, lower):
    """Keep every registered footing and wall knot. Only the top wall ring may slide."""
    from .topology import normal

    v = q["v"].copy()
    walls = q["f"][lower]
    # Preserve a simple plane's original side triangulation whenever no new
    # roof break intersects an outside edge. More complex partitions need the
    # measured shoulder to avoid T junctions on their immutable lower ring.
    top, faces, _ = shell.make()
    perimeter = np.unique(edges(faces))
    lookup = {tuple(top[i, :2]): top[i, 2] for i in perimeter}
    baseline = normal(v, walls)
    if len(lookup) == len(perimeter) == len(ring):
        v[ring, 2] = [lookup[tuple(p)] for p in v[ring, :2]]
    else:
        datum = float(top[:, 2].min()) - 0.17
        v[ring, 2] = datum
        join_perimeter(shell, hull, hull, datum)
        top, faces, _ = shell.make()
    need(np.all(np.sum(normal(v, walls) * baseline, axis=1) > 0), "wall inversion at eave")
    return weld(np.vstack([v[walls], top[faces]]))
