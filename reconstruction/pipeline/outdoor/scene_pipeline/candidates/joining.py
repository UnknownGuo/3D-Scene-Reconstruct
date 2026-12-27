"""Single-object contact union adapted from coarse and fuse. Never bridge unknown gaps."""

import manifold3d as mf
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .topology import edges, incidence, need, normal


def check(v, f, *, allow_contacts=False):
    """Check topology and signed volume. The assessment stage adds exact intersection tests."""
    need(v.ndim == 2 and v.shape[1] == 3 and np.isfinite(v).all(), "invalid vertices")
    need(
        f.ndim == 2
        and f.shape[1] == 3
        and len(f)
        and f.dtype.kind in "ui"
        and f.min() >= 0
        and f.max() < len(v),
        "invalid triangles",
    )
    defects = incidence(f, len(v))
    need(not any(defects.values()), f"invalid mesh incidence {defects}")
    duplicates = len(v) - len(np.unique(v, axis=0))
    need(allow_contacts or duplicates == 0, "duplicate vertex position")
    n = normal(v, f)
    area = np.linalg.norm(n, axis=1)
    need((area > 1.0e-13).all(), "degenerate face")
    volume = float(np.sum(n * (v[f[:, 0]] - v.mean(0))) / 6)
    need(volume > 0, "nonpositive volume")
    return dict(
        **defects, volume_m3=volume, duplicate_positions=duplicates, min_area=float(area.min()) / 2
    )


def _parts(f):
    _, index, counts = edges(f)
    need(np.all(counts == 2), "open component")
    adjacency = np.argsort(index).reshape(-1, 2) // 3
    graph = coo_matrix((np.ones(len(adjacency)), adjacency.T), shape=(len(f),) * 2)
    return connected_components(graph, directed=False)


def _union(v, f, count, labels):
    parts = []
    for i in range(count):
        ids = np.flatnonzero(labels == i)
        ix, sub = np.unique(f[ids], return_inverse=True)
        sub = sub.reshape(-1, 3)
        check(v[ix], sub)
        piece = mf.Manifold(
            mf.Mesh64(v[ix].copy(), sub.astype("uint64"), face_id=ids.astype("uint64"))
        )
        need(piece.status() == mf.Error.NoError, f"invalid component {i}")
        parts.append(piece)
    joined = mf.Manifold.batch_boolean(parts, mf.OpType.Add)
    need(joined.status() == mf.Error.NoError, "failed building union")
    result = joined.to_mesh64()
    vertices = np.asarray(result.vert_properties)[:, :3].copy()
    faces = np.asarray(result.tri_verts, dtype="i4").copy()
    source = np.asarray(result.face_id, dtype=int)
    need(
        len(faces) and len(source) == len(faces) and source.min() >= 0 and source.max() < len(f),
        "lost surface provenance",
    )
    need(_parts(faces)[0] == 1, "components have no shared contact area")
    return vertices, faces, source


def _verify(before, after, f0, f1):
    """A direct contact union must conserve occupied volume to arithmetic roundoff."""
    old = check(before, f0, allow_contacts=True)["volume_m3"]
    new = check(after, f1)["volume_m3"]
    # Both signed volume sums use a local origin. Bound accumulation noise by
    # machine epsilon, triangle count and the enclosing box (no geometric tolerance).
    bound = np.finfo(float).eps * (len(f0) + len(f1)) * np.prod(np.ptp(before, axis=0))
    need(abs(new - old) <= bound, "interpenetrating components or changed union volume")
    return {"original_m3": old, "joined_m3": new, "difference_m3": new - old}


def prepare(base):
    """Work on a candidate-only copy. LoD1 observation and evaluation stay untouched."""
    v, f = np.asarray(base["v"], float), np.asarray(base["f"])
    check(v, f, allow_contacts=True)
    for name in ("mat", "evidence"):
        need(np.shape(base[name]) == (len(f),), f"missing per-face {name}")
    count, labels = _parts(f)
    if count == 1:
        check(v, f)
        return dict(base, v=v, f=f)
    new_v, new_f, source = _union(v, f, count, labels)
    info = {
        "method": "same-object face contact union, no gap extension",
        "before": int(count),
        "after": 1,
        "float64": _verify(v, new_v, f, new_f),
        "float32": _verify(
            v.astype("f4").astype(float), new_v.astype("f4").astype(float), f, new_f
        ),
        "face_mapping": "source triangle material and evidence",
    }
    return dict(
        base,
        v=new_v,
        f=new_f,
        mat=np.asarray(base["mat"])[source],
        evidence=np.asarray(base["evidence"])[source],
        meta=dict(base["meta"], weld=info),
    )
