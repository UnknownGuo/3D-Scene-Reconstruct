"""Check exact surface points in validation images without relocating difficult sites.

Provide a private JSON list of existing points (face, xyz, id) and the product
manifest digest. Image crops and projection records stay off the public ledger.
This audit only reports what can be seen. It does not change any scene label.
"""

from pathlib import Path
import argparse
import numpy as np

from scratch.m3.train_workspace import digest
from scratch.m3.rf.solve import load_json, publish


def select_pair(views, minimum):
    if not np.isfinite(minimum) or not 0 < minimum < 180:
        raise ValueError("invalid angular bound")
    best = -1.0
    result = []
    for i, (a, d, s) in enumerate(views):
        for c, e, t in views[i + 1 :]:
            if a["gi"] == c["gi"]:
                raise ValueError("duplicate camera")
            angle = float(np.degrees(np.arccos(np.clip(d @ e, -1.0, 1.0))))
            if angle < minimum:
                continue
            score = min(s, t) * min(angle / (2 * minimum), 1.0)
            if score > best:
                best = score
                result = [a, c] if s >= t else [c, a]
    return result


def check_xyz(tri, points, tolerance=1e-3):
    if (
        tri.shape != (len(points), 3, 3)
        or points.shape != (len(points), 3)
        or not np.isfinite(points).all()
        or not np.isfinite(tri).all()
    ):
        raise ValueError("invalid surface points")
    # The closest point lies either inside the projected triangle or on an edge.
    # Keep this vectorized and in double precision even for high aspect ratios.
    edges = np.roll(tri, -1, axis=1) - tri
    n = np.cross(edges[:, 0], -edges[:, 2])
    length = np.linalg.norm(n, axis=1)
    if not np.all(length > 0):
        raise ValueError("degenerate source triangle")
    n /= length[:, None]
    rel = points[:, None] - tri
    inward = np.sum(np.cross(edges, rel) * n[:, None], axis=2)
    inside = (inward >= 0.0).all(1)
    plane = np.abs((rel[:, 0] * n).sum(1))
    scales = np.clip((rel * edges).sum(2) / (edges**2).sum(2), 0.0, 1.0)
    boundary = np.linalg.norm(rel - scales[:, :, None] * edges, axis=2).min(1)
    err = np.where(inside, plane, boundary)
    if np.any(~np.isfinite(err)) or np.any(err > tolerance):
        raise ValueError("anchor not on source face")
    return n


def visible(points, ids, normals, items, rt, opt):
    from scratch.m3.photo_surface import project

    counts = np.zeros((len(points), 4), dtype=int)
    views = [[] for _ in ids]
    for gi, (cam, _, _) in items.items():
        if gi % 10 != 5 or cam[0] != gi:
            raise ValueError("need bound validation cameras")
        uv, ok = project(points, cam)
        ix = np.flatnonzero(ok)
        if not ix.size:
            continue
        delta = points[ix] - cam[2]
        dist = np.linalg.norm(delta, axis=1)
        u = delta / dist[:, None]
        cos = np.abs(np.sum(normals[ix] * u, axis=1))
        scale = dist / np.diag(cam[4])[:2].mean()
        margin = np.minimum(uv[ix], cam[-1] - uv[ix]).min(1) * scale
        rays = np.column_stack([np.broadcast_to(cam[2], delta.shape), u])
        hits = rt.cast_rays(np.ascontiguousarray(rays, np.float32), nthreads=1)
        first = hits["primitive_ids"].numpy()
        difference = hits["t_hit"].numpy() - dist
        counts[ix, 0] += 1
        counts[ix, 1] += difference < -1
        seen = (first == ids[ix]) & (np.abs(difference) < 0.01)
        counts[ix, 2] += seen
        eligible = (
            seen
            & (margin >= opt["margin"])
            & (cos >= opt["cosine"])
            & (scale <= opt["max_mpp"])
        )
        counts[ix, 3] += eligible
        for k in np.flatnonzero(eligible):
            i = ix[k]
            views[i].append(
                (
                    dict(gi=int(gi), uv=uv[i].tolist(), mpp=float(scale[k])),
                    u[k],
                    float(cos[k] / scale[k]),
                )
            )
    return counts, [select_pair(v, opt["degrees"]) for v in views]


def run(root, anchors, views, frozen, selection, options, out):
    from scratch.m4 import evaluation
    from scratch.m3.qa import proposal_cards
    from scratch.m3.refine.geometry import scene
    import building_instances as bi
    import cv2

    cv2.setNumThreads(1)
    if out.exists():
        raise FileExistsError(out)
    source = load_json(anchors)
    product = root / "product/manifest.json"
    info = load_json(product)
    if source["product"] != digest(product) or info["binding"]["manifest"] != digest(
        root / "bound/mesh_manifest.json"
    ):
        raise ValueError("source manifest changed")
    v, f, b, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if info["binding"]["mesh"] != digest(Path(b["path"])):
        raise ValueError("different mesh")
    rows = source["points"]
    ids = np.asarray([r["face"] for r in rows])
    if (
        not len(rows)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= len(f)
        or len({r["id"] for r in rows}) != len(rows)
    ):
        raise ValueError("invalid review anchors")
    pts = np.asarray([r["xyz"] for r in rows], dtype=float)
    normals = check_xyz(v[f[ids]].astype(float), pts)
    items = evaluation.load(frozen, selection, views, "val")
    opt = load_json(options)
    counts, pairs = visible(pts, ids, normals, items, scene(v, f), opt)
    out.mkdir(parents=True)
    ready = []
    public = []
    for i, (r, c, pair) in enumerate(zip(rows, counts, pairs, strict=True)):
        if pair:
            ready.append(dict(id=i + 1, pair=pair))
        public.append(
            dict(
                id=r["id"],
                ordinal=i + 1,
                inside=int(c[0]),
                earlier_1m=int(c[1]),
                same_face=int(c[2]),
                eligible=int(c[3]),
                pair=bool(pair),
            )
        )
    plates = proposal_cards.draw(out, items, ready, size=225) if ready else {}
    publish(out / "projection_private.json", dict(pairs=ready, plates=plates))
    publish(
        out / "summary.json",
        dict(
            anchors=digest(anchors),
            product=digest(product),
            options=opt,
            code=digest(Path(__file__)),
            split="val",
            views=digest(views / "binding.json"),
            n_views=len(items),
            projection=digest(out / "projection_private.json"),
            points=public,
        ),
    )
    print(len(ready), "pairs from", len(rows), "locations")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "anchors", "views", "frozen", "selection", "options", "out"):
        a.add_argument(k, type=Path)
    run(**vars(a.parse_args()))
