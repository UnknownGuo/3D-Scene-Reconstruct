"""Independent partition checks on the actual triangles. No ground-truth accuracy is inferred."""

import numpy as np

from common import Grid, Scene, decode, ensure, read, save


def seams(g, domain, objects):
    # Quantize XY back to the shared *corner* lattice, not the array of cell centres.
    z = np.full((g.h + 1) * (g.w + 1), np.nan)
    edges = []
    counts = 0
    for rec, v, f, _ in objects:
        corner = (v[:, :2].astype("f8") - g.origin) / g.s
        xy = np.rint(corner).astype("i8")
        ensure(np.max(np.abs(xy - corner)) < 0.002, "ground corner off grid")
        ensure(
            (xy >= 0).all() and (xy[:, 0] <= g.w).all() and (xy[:, 1] <= g.h).all(),
            "ground corner outside grid",
        )
        ids = xy[:, 1] * (g.w + 1) + xy[:, 0]
        old = z[ids]
        sel = np.isfinite(old)
        ensure(np.allclose(old[sel], v[sel, 2], rtol=0, atol=0.00005), "inconsistent tile edge heights")
        z[ids] = v[:, 2]
        p = xy[f]
        a = p[:, 1] - p[:, 0]
        b = p[:, 2] - p[:, 0]
        ensure((a[:, 0] * b[:, 1] > a[:, 1] * b[:, 0]).all(), "flipped or zero-area floor face")
        e = ids[f]
        u = e.ravel()
        t = e[:, [1, 2, 0]].ravel()
        edges.append(np.minimum(u, t) * len(z) + np.maximum(u, t))
        counts += len(f)
    expected = sum(np.count_nonzero(np.diff(np.pad(domain.astype("i"), 1), axis=i)) for i in (0, 1))
    if not edges:
        ensure(not domain.any(), "empty ground delivery")
        return {"edges": 0, "perimeter_m": 0.0, "triangles": 0}
    x, n = np.unique(np.concatenate(edges), return_counts=True)
    ensure(n.max() <= 2, "overlapping terrain edges")
    u, t = np.divmod(x[n == 1], len(z))
    width = g.w + 1
    v0, h0 = np.divmod(u, width)
    v1, h1 = np.divmod(t, width)
    ensure(((v0 == v1) | (h0 == h1)).all(), "internal seam or missing triangle")
    per = (np.abs(h1 - h0) + np.abs(v1 - v0)).sum()
    ensure(per == expected, "ground has open interior boundaries")
    return {
        "edges": len(x),
        "triangles": counts,
        "perimeter_m": float(per * g.s),
        "vertices": int(np.isfinite(z).sum()),
    }


def check(s):
    g = Grid(s.evidence()["grid"])
    floor = np.load(s.work / "ground.npz")["domain"]
    q = seams(g, floor, decode(s, "terrain"))
    train = read(s.work / "train.json")
    vehicles = read(s.work / "vehicles.json")
    for a in vehicles:
        rotation = np.asarray(a["rotation"])
        ensure(
            len(set(a["views"])) == len(a["views"]) and all(str(f) in train for f in a["views"]),
            "mixed views",
        )
        ensure(
            np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) and np.linalg.det(rotation) > 0,
            "vehicle frame",
        )
    tree_count = 0
    stems = 0
    for obj, v, f, part in decode(s, "trees"):
        ensure(set(np.unique(part)) == {0, 1, 2, 3}, "tree group parts")
        ensure(
            len(obj["stems"]) == obj["stem_count"] and obj["points"] > 0 and len(obj["profile"]) == 4,
            "invalid tree",
        )
        ensure(np.isfinite(v).all(), "invalid vegetation geometry")
        tree_count += 1
        stems += obj["stem_count"]
    footprints = read(s.work / "footprints.json")
    ensure(
        all(t["area"] > 0 and t["top"] > t["foot"] for t in footprints), "negative building dimensions"
    )
    out = dict(
        floor=q,
        vehicles=len(vehicles),
        train_images=len(train),
        trees=tree_count,
        stems=stems,
        buildings=len(footprints),
    )
    save(s.work / "topology.json", out)
    print(out)


if __name__ == "__main__":
    check(Scene())
