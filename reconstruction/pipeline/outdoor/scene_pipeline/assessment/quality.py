"""Stage 4 solid gate and unmasked point/triangle distances, in scene metres."""

import numpy as np

from ..candidates.topology import incidence, need, normal


class CandidateRejected(ValueError):
    """Only an invalid proposal may be skipped. Never wrap input or solver failures."""


def require_candidate(condition, message):
    if not condition:
        raise CandidateRejected(str(message))


def f32(v):
    return v.astype("f4").astype("f8")


def validate(q, check=need):
    v, f = q["v"], q["f"]
    check(v.ndim == 2 and v.shape[1] == 3 and np.isfinite(v).all(), "invalid building vertices")
    check(
        f.ndim == 2
        and f.shape[1] == 3
        and len(f) > 0
        and f.dtype.kind in "iu"
        and f.min() >= 0
        and f.max() < len(v),
        "invalid building faces",
    )


def near(v, f, x):
    """libigl uses an AABB tree. Avoid a points x faces distance tensor."""
    from igl import point_mesh_squared_distance

    if not len(x):
        return np.empty(0, "i4"), np.empty((0, 3)), np.empty(0)
    d, ids, closest = point_mesh_squared_distance(x, v, f.astype("i8", copy=False))
    need(
        len(d) == len(x)
        and np.isfinite(d).all()
        and np.isfinite(closest).all()
        and (d >= 0).all()
        and (ids >= 0).all()
        and (ids < len(f)).all(),
        "invalid nearest surface",
    )
    return ids, closest, np.sqrt(d)


def quality(v, f):
    """Equivalent to coarse.check at each precision, with CGAL detection through libigl."""
    import trimesh
    from igl.copyleft.cgal import remesh_self_intersections

    require_candidate(np.isfinite(v).all(), "nonfinite exported solid")
    area2 = np.linalg.norm(normal(v, f), axis=1)
    ix = incidence(f, len(v))
    degenerate = int(np.count_nonzero(area2 <= 1e-13))
    require_candidate(
        not any(ix.values()) and not degenerate, ("unclosed or degenerate building", ix, degenerate)
    )
    mesh = trimesh.Trimesh(v, f, process=False)
    require_candidate(mesh.is_volume, "nonpositive building volume")
    # Reject crossings and coplanar overlaps, never silently repair the submitted mesh.
    _, _, hits, _, _ = remesh_self_intersections(v, f.astype("i8", copy=False), detect_only=True)
    require_candidate(not len(hits), ("self-intersecting building", len(hits), hits[:1].tolist()))
    require_candidate(mesh.body_count == 1, "separated building components")
    return dict(
        **ix,
        degenerate=degenerate,
        min_area=float(area2.min()) / 2,
        crossings=len(hits),
        exact_self_count=len(hits),
        example_pair=None,
        volume_m3=float(mesh.volume),
        positive=True,
        duplicate_positions=len(v) - len(np.unique(v, axis=0)),
        ok=True,
        kernel="libigl/CGAL detect_only",
    )
