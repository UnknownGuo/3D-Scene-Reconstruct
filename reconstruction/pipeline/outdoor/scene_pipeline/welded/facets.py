"""Face roles, evidence, topology and portable metadata for the shared surface ledger."""

import numpy as np

from .exchange import EV

# All hashes below bind the float32 and integer arrays actually passed to the physical engine.
PARTS = (
    "other",
    "roof",
    "wall",
    "base",
    "parapet",
    "tower",
    "dormer",
    "skylight",
    "pillar",
    "arch",
    "passage",
    "step",
    "deck",
)


def part(k):
    for i, name in enumerate(PARTS[1:], 1):
        if str(k).lower().startswith(name):
            return i
    return 0


def evidence_report(a, ev):
    weight = np.bincount(ev, weights=a, minlength=4)
    count = np.bincount(ev, minlength=4)
    return dict(
        faces=dict(zip(EV, count.tolist())),
        area_fraction=dict(zip(EV, (weight / max(float(weight.sum()), 1.0e-16)).tolist())),
    )


def edges(v, f):
    # Every directed edge must occur once in each orientation.
    x = f.astype(np.int64)
    e = np.stack((x, np.roll(x, -1, axis=1)), axis=2).reshape(-1, 2)
    a, b = e[:, 0], e[:, 1]
    m = 1 + len(v)
    u = np.minimum(a, b) * m + np.maximum(a, b)
    keys, n = np.unique(u, return_counts=True)
    bad = int((n == 1).sum())
    over = int((n > 2).sum())
    same = int(len(u) - len(np.unique(a * m + b)))
    vol = float(np.einsum("ij,ij->", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) / 6)
    return dict(
        open_edges=bad, non_manifold_edges=over, repeated_direction=same, signed_volume_m3=vol
    )


def narrow(d):
    keys = [
        "method",
        "source_key",
        "source_sha256",
        "group_names",
        "construction_type",
        "subtype",
        "parent",
        "model",
        "type",
        "vehicle_type",
        "part_index",
        "assembly",
        "template",
        "class",
        "body_id",
        "mount",
        "group",
        "role",
        "part",
        "material_basis",
        "source_note",
        "material_confidence",
        "geometry_source",
        "height_source",
        "bare_soil_height",
        "observed_definition",
        "material_identification",
        "support",
        "provenance",
        "evidence_source",
        "origin_id",
        "suspension",
        "evidence",
        "source_id",
        "roof_type",
        "source_name",
        "component",
        "family",
        "decision",
        "confidence",
    ]
    return {
        k: d[k]
        for k in keys
        if k in d and (k == "group_names" or len(str(d[k])) < 800) and not str(d[k]).startswith("/")
    }


def sections(d):
    g = d["groups"]
    q = d["meta"].get("group_names") or {}
    if not isinstance(q, dict):
        return np.zeros(len(g), np.uint8)
    if g.min() >= 0 and g.max() < 1000000:
        m = np.zeros(int(g.max()) + 1, np.uint8)
        for a, k in q.items():
            if str(a).isdigit() and int(a) < len(m):
                m[int(a)] = part(k)
        return m[g]
    return np.asarray([part(q.get(str(i), "")) for i in g], np.uint8)
