"""Geometry-only portions of product coarse, base and domains (scene XYZ, metres)."""

import numpy as np
import shapely as sh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def need(cond, why):
    if not cond:
        raise ValueError(str(why))


def upward(t):
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return n[:, 2] > 1.0e-6 * np.linalg.norm(n, axis=1)


def normal(v, f):
    tr = v[f]
    return np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])


def edges(f):
    ed = f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _pairs, i, inv, n = np.unique(
        np.sort(ed, axis=1), axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    return ed[i], inv.reshape(-1), n


def incidence(f, V):
    # Directed vertex links must form exactly one cycle per used vertex.
    _e, i, n = edges(f)
    h = f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    miss = np.count_nonzero(n == 1)
    bad = np.count_nonzero(n > 2)
    ori = int(np.count_nonzero(np.bincount(i, weights=np.where(h[:, 0] < h[:, 1], 1, -1))))
    if miss or bad or ori:
        return {"open_edges": miss, "non_manifold_edges": bad, "bad_winding": ori, "bad_links": -1}
    # Halfedge -> opposite across its undirected edge -> next emanating from the same vertex.
    ordered = np.argsort(i).reshape(-1, 2)
    flip = np.empty(len(i), np.int32)
    flip[ordered] = ordered[:, ::-1]
    nxt = 3 * (flip // 3) + (flip + 1) % 3
    adj = coo_matrix((np.ones(len(nxt), "u1"), (np.arange(len(nxt)), nxt)), shape=(len(nxt),) * 2)
    rings = connected_components(adj, directed=False, return_labels=False)
    nV = len(np.unique(f))
    return {
        "open_edges": miss,
        "non_manifold_edges": bad,
        "bad_winding": ori,
        "bad_links": int(rings) - nV,
        "unused": V - nV,
    }


def regular_groups(v, f, degrees=0.75, source_ids=None):
    area = normal(v, f)
    norm = area / np.maximum(np.linalg.norm(area, axis=1, keepdims=True), 1.0e-15)
    role = np.where(norm[:, 2] > 0.12, 1, np.where(norm[:, 2] < -0.12, 3, 2))
    _e, ix, c = edges(f)
    need((c == 2).all(), "group topology")
    edgefaces = np.argsort(ix).reshape(-1, 2) // 3
    p, q = edgefaces.T
    keep = (role[p] == role[q]) & ((norm[p] * norm[q]).sum(1) > np.cos(np.radians(degrees)))
    if source_ids is not None:
        keep &= source_ids[p] == source_ids[q]
    mat = coo_matrix((np.ones(keep.sum(), "u1"), (p[keep], q[keep])), shape=(len(f),) * 2)
    n, g = connected_components(mat, directed=False)
    first = np.full(n, len(f))
    np.minimum.at(first, g, np.arange(len(f)))
    label = role[first]
    groups = {
        i + 1: ("roof", "wall", "base")[kind - 1] + f"_{i + 1:04d}" for i, kind in enumerate(label)
    }
    return (
        g + 1,
        groups,
        dict(zip(("roof", "wall", "base"), np.bincount(label, minlength=4)[1:].tolist())),
    )


def project_roof(q, X):
    # Exact XY containment and barycentric evaluation on the upper envelope.
    v, f = q["v"], q["f"]
    a = normal(v, f)
    k = np.flatnonzero(a[:, 2] > np.linalg.norm(a, axis=1) * 0.12)
    up = sh.polygons(v[f[k], :2])
    j, i = sh.STRtree(up).query(sh.points(X[:, :2]), predicate="intersects")
    ix = k[i]
    p = v[f[ix, 0]]
    dz = np.sum((p[:, :2] - X[j, :2]) * a[ix, :2], axis=1) / a[ix, 2]
    z = p[:, 2] + dz
    h = np.full(len(X), -np.inf)
    np.maximum.at(h, j, z)
    face = np.full(len(X), -1, "i4")
    keep = z == h[j]
    face[j[keep]] = ix[keep]
    return h, face


def solid(v, f):
    import manifold3d as mf

    return mf.Manifold(
        mf.Mesh64(
            np.array(v, dtype="f8", order="C", copy=True),
            np.array(f, dtype="uint64", order="C", copy=True),
        )
    )
