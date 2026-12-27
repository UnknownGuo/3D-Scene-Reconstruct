"""Decompose named parts without changing their world coordinates or triangles."""

import numpy as np

from coreio import require

from ..welded.facets import edges


def closed(v, f):
    topology = edges(v.astype(float), f)
    return (
        topology["open_edges"]
        == topology["non_manifold_edges"]
        == topology["repeated_direction"]
        == 0
        and topology["signed_volume_m3"] > 0
    )


def first_index(xyz):
    """First-appearance indexing is independent of instance orientation."""
    vertices, first, ids = np.unique(
        xyz.reshape(-1, 3), axis=0, return_index=True, return_inverse=True
    )
    order = np.argsort(first)
    return vertices[order], np.argsort(order)[ids.reshape(-1, 3)]


def _extract(v, f):
    used, indices = np.unique(f, return_inverse=True)
    return v[used], indices.reshape(-1, 3)


def _unnamed_parts(v, f, t):
    """Old triangle soups have no wheel labels. Keep each shell with an explicit source note."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    graph = csr_matrix((np.ones(len(a), bool), (a, b)), shape=(len(v), len(v)))
    _, labels = connected_components(graph, directed=False)
    # The largest-volume shell owns the original ID, without inferring part materials.
    q = (v - t[:3, 3])[f]
    volumes = np.einsum("ij,ij->i", q[:, 0], np.cross(q[:, 1], q[:, 2]))
    group = labels[f[:, 0]]
    body = np.bincount(group, weights=volumes).argmax()
    ordering = [body, *[i for i in np.unique(group) if i != body]]
    return np.argsort(ordering)[group]


def vehicle(row, xyz, instance, t):
    key = row["id"]
    t[:3, :3] = np.asarray(row["R"]) * row.get("template_scale", [1, 1, 1])
    require(np.linalg.det(t[:3, :3]) > 0, "vehicle transform " + key)
    if instance is None:
        v, f = first_index(xyz)
        return v, f, t, None, "legacy triangle soup"
    f, m, parts = instance
    require(
        m.shape == (4, 4)
        and np.array_equal(t[:3, 3], m[:3, 3])
        and np.array_equal(m[3], t[3])
        and np.allclose(t[:3, :3], m[:3, :3], atol=0.00002),
        "vehicle transform " + key,
    )
    require(
        f.shape == xyz.shape[:2] and f.dtype.kind in "iu" and f.min() >= 0 and f.max() < f.size,
        "vehicle face table " + key,
    )
    used, ids = np.unique(f, return_inverse=True)
    f = ids.reshape(-1, 3)
    v = np.empty((len(used), 3), "f")
    v[f] = xyz
    require(np.array_equal(v[f], xyz), "vehicle vertex mismatch " + key)
    if parts is not None:
        require(
            parts.shape == (len(f),)
            and parts.dtype.kind in "iu"
            and np.array_equal(np.unique(parts), np.arange(len(np.unique(parts)))),
            "vehicle part labels " + key,
        )
    return v, f, m, parts, "reopened template"


def car_parts(key, v, f, t, parts):
    named = parts is not None
    if not named:
        parts = _unnamed_parts(v, f, t)
    for i in np.unique(parts):
        local, tri = _extract(v, f[parts == i])
        if not closed(local, tri):
            # Restore exact split seams only. Never round, cap or move source geometry.
            local, tri = first_index(local[tri])
        suffix = ("_W" if named else "_P") + str(i) if i else ""
        part = "body" if i == 0 else ("wheel" if named else "unclassified component")
        yield key + suffix, local, tri, int(i), part


def tree_parts(row, v, f):
    group = np.full(len(v), -1, "i")
    names = set()
    for name, start, end in row["vertex_groups"]:
        require(
            name in ("主干", "树冠")
            and name not in names
            and 0 <= start < end <= len(v)
            and (group[start:end] == -1).all(),
            "tree partition",
        )
        names.add(name)
        group[start:end] = int(name == "主干")
    require(
        "树冠" in names and (group >= 0).all() and (group[f] == group[f[:, :1]]).all(),
        "tree component",
    )
    for i in np.unique(group):
        local, tri = _extract(v, f[group[f[:, 0]] == i])
        yield row["id"] + ("_trunk" if i else ""), local, tri, ("trunk" if i else "canopy")
