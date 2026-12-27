"""LoD2.2 development measurements on fixed modeling observations.

prepare() freezes per-building domains and visibility before proposal generation.
evaluate_prepared() measures each proposal and annotates its exchange object.
Promotion requires the caller's neighbor check and stage-4 decision.
"""

import numpy as np

from ..candidates.topology import need
from .domains import fixed, shape_stats
from .precision import coherent, proven_faces
from .quality import CandidateRejected, f32, quality, require_candidate, validate
from .rayproof import reference, stats
from .support import closure, footprint
from .terrain import Terrain

__all__ = ["CandidateRejected", "Terrain", "evaluate", "evaluate_prepared", "prepare"]


def _building(q, check=need):
    check(q.get("kind") == "building", "a building is required")
    # v already stores world XYZ. The editing transform is retained, never applied twice.
    t = np.asarray(q["transform"])
    check(
        t.shape == (4, 4)
        and np.isfinite(t).all()
        and np.allclose(t[3], [0, 0, 0, 1])
        and abs(np.linalg.det(t[:3, :3])) >= 1e-10,
        "invalid building transform",
    )
    validate(q, check)


def prepare(base, points, rays, land):
    """Use XYZ metres and depth(camera) in camera-axis metres. No evaluation frames."""
    _building(base)
    terrain = land if isinstance(land, Terrain) else Terrain(land)
    c = fixed(base, terrain, points, rays)
    reference(c, rays["neighbors"])
    c["before"] = shape_stats(base, c, c["old"])[0]
    c["description"]["ground"] = "reopened" if terrain.flip is not None else "grid SW-NE"
    return c


def evaluate_prepared(context, candidate):
    """Measure on the unchanged sample pool. Invalid solids and open rims raise ValueError."""
    q, c = candidate, context
    _building(q, require_candidate)
    need(
        q is not c["q"] and all(q[k] == c["q"][k] for k in ("site", "oid")),
        "candidate must replace this building",
    )
    require_candidate(
        np.array_equal(q["transform"], c["q"]["transform"]), "building transform changed"
    )
    q["meta"] = meta = dict(q["meta"])
    meta["quality"] = quality(q["v"], q["f"])
    meta["quality_float32"] = quality(f32(q["v"]), q["f"])
    meta["post_seat"] = contact = closure(q, c["t"])
    require_candidate(contact["worst"] <= 0.001, ("unclosed rim", contact))
    precision, _ = coherent(q, True)
    meta["precision"] = precision
    measured, ids, Q, d = shape_stats(q, c)
    source = proven_faces(q, c, ids, Q, d)
    result = {
        "method": meta["fit"]["kind"],
        "generated": True,
        "measured": measured,
        "precision": precision,
        "rays": stats(c, q),
        "foot": footprint(q, c),
        "closure": contact,
        "evidence": source,
        "quality": meta["quality"],
        "quality_float32": meta["quality_float32"],
        "groups": meta["group_counts"],
        "n_f": len(q["f"]),
    }
    return c, result, c["before"]


def evaluate(base, candidate, points, rays, land):
    """Single-candidate convenience wrapper. Reuse prepare() for multiple proposals."""
    return evaluate_prepared(prepare(base, points, rays, land), candidate)
