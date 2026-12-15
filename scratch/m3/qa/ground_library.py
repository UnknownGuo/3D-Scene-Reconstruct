"""Training only. Draw diverse surface examples in fixed training cells.

The first 80% and last 20% are determined by the existing spatial hash, not
the image split. Never read validation labels. Previous diagnostic sites only
exclude neighbouring training examples and are retained for secondary checks.
"""

from pathlib import Path
import argparse
import numpy as np
from scipy.spatial import cKDTree
from scratch.m3.qa import coarse_context as cc, stratified_sample as st, proposal_cards
from scratch.m3.refine import patch_probe as pp, patch_vote as pv, terrain_grid
from scratch.m3.train_workspace import digest
from scratch.m3.rf.solve import load_json, publish


def options(path):
    here = Path(__file__).parent
    ref = here.parent / "refine"
    v = load_json(path)
    ctx = load_json(here / "coarse_context.json")
    ground = load_json(ref / "supplement.json")
    height = load_json(ref / "elevated.json")
    probe = load_json(ref / "patch_probe.json")
    v.update(
        sight={
            k: ctx[k]
            for k in (
                "min_angle",
                "min_cosine",
                "max_mpp",
                "windows_m",
                "max_views",
                "min_views",
                "min_agreement",
            )
        },
        geometry={
            **{k: ground[k] for k in ("ground_abs_nz", "ground_delta_m")},
            **{k: height[k] for k in ("max_nearest_m", "max_spread_m")},
        },
        split={k: probe[k] for k in ("salt_cell_m", "seed")},
    )
    if (
        min(v["training_spacing_m"], v["exclusion_m"]) <= 0
        or v["soil_per_zone"] < v["per_label"]
        or not 2 <= v["neighbours"] <= v["per_label"]
        or v["exclusion_m"] < max(ctx["windows_m"]) / 2
    ):
        raise ValueError("unsafe spacing or sample size")
    return v


def ground_mask(t, reg, opt):
    if any(
        t[k].shape != reg.shape
        for k in ("face", "terrain", "top", "spread", "up", "nearest")
    ):
        raise ValueError("mismatched raster")
    return (
        ((reg & 1) > 0)
        & (t["face"] >= 0)
        & (t["up"] >= opt["ground_abs_nz"])
        & (t["up"] <= 1.00001)
        & (abs(t["top"] - t["terrain"]) <= opt["ground_delta_m"])
        & (t["spread"] >= 0)
        & (t["spread"] <= opt["max_spread_m"])
        & (t["nearest"] >= 0)
        & (t["nearest"] <= opt["max_nearest_m"])
    )


def tags(reg, labels):
    if (
        reg.shape != labels.shape
        or labels.ndim != 1
        or labels.dtype.kind not in "iu"
        or ((labels < 0) | (labels > 7)).any()
        or not (reg & 1).all()
    ):
        raise ValueError("foreign class or zone")
    return (
        1
        + np.select([labels == 5, labels == 2, labels == 4], [0, 1, 2], default=3)
        + 4 * ((reg & 2) == 0)
    )


def normalize(a):
    mag = np.linalg.norm(a, axis=-1, keepdims=True)
    if a.ndim != 2 or not np.isfinite(mag).all() or (mag <= 0).any():
        raise ValueError("bad embeddings")
    return a / mag


def gather(views, cams, cache, key, opts, receipts, probe, max_views):
    """Only use the four adjacent patch tokens interpolated at the first hit."""
    jobs = {}
    if len(cams) != len(set(c[0] for c in cams)) or any(c[0] % 5 == 0 for c in cams):
        raise ValueError("unbound frame")
    by_id = {c[0]: c for c in cams}
    matrix = np.zeros((len(views), max_views, opts["dim"]), np.float32)
    source = np.full(matrix.shape[:2], -1, int)
    for i, seq in enumerate(views):
        if len(seq) > max_views or len(set(p[1] for p in seq)) != len(seq):
            raise ValueError("duplicate view")
        for j, (_, gi, _, pos, _) in enumerate(seq):
            if gi not in by_id:
                raise ValueError("foreign view")
            jobs.setdefault(gi, []).append((i, j, pos))
    for gi, rows in sorted(jobs.items()):
        cam = by_id[gi]
        if probe["features"][str(gi)] != digest(cache / f"{gi}.json"):
            raise ValueError("unverified features")
        z = pp.cache_record(cam, cache, key, opts, receipts)
        grid = np.array(z.shape[1::-1])
        ij = np.array([(i, j) for i, j, uv in rows])
        uv = np.array([uv for i, j, uv in rows])
        coord = uv * grid / cam[-1] - 0.5
        ok = np.all((coord >= 0) & (coord < grid - 1), axis=1)
        i, j = ij[ok].T
        if len(i):
            matrix[i, j] = normalize(pv.bilinear(z, coord[ok]))
            source[i, j] = gi
    counts = (source >= 0).sum(1)
    pooled = matrix.sum(1)
    pooled[counts > 0] = normalize(pooled[counts > 0])
    return matrix, source, pooled


def representatives(points, ids, groups, vec, valid, opt):
    """Alternate a seeded uniform draw with farthest-feature exemplars."""
    if (
        vec.ndim != 2
        or not np.isfinite(vec).all()
        or points.shape != (len(ids), 3)
        or not np.isfinite(points).all()
        or len(vec) != len(ids)
        or valid.dtype != bool
        or groups.shape != ids.shape
        or valid.shape != ids.shape
        or (ids < 0).any()
        or not np.allclose(np.linalg.norm(vec[valid], axis=1), 1, atol=1e-5)
    ):
        raise ValueError("inconsistent eligible features")
    rng = np.random.default_rng(opt["seed"])
    selected = []
    free = valid.copy()
    cells = cKDTree(points[:, :2])
    for group in sorted(np.unique(groups)):
        k = opt["soil_per_zone"] if group in (1, 5) else opt["per_label"]
        pool = rng.permutation(np.flatnonzero(free & (groups == group)))
        nearest = np.full(len(pool), -np.inf)
        for j in range(k):
            ix = np.flatnonzero(free[pool])
            if not len(ix):
                break
            i = pool[ix[0 if j % 2 == 0 else np.argmin(nearest[ix])]]
            selected.append(i)
            free[ids == ids[i]] = False
            free[cells.query_ball_point(points[i, :2], opt["training_spacing_m"])] = (
                False
            )
            nearest = np.maximum(nearest, vec[pool] @ vec[i])
    return rng.permutation(np.asarray(selected, int))


def photos(root, receipts, cams, used):
    from common import load_config

    base = Path(load_config()["project"]["photo_root"]).resolve()
    items = {}
    for cam in cams:
        gi, name = cam[:2]
        if gi not in used:
            continue
        k = f"seg_{gi}"
        path = root / "semantic/verified_seg/A" / (k + ".done.json")
        f = (base / name).resolve()
        if digest(path) != receipts[k] or not f.is_relative_to(base):
            raise ValueError("different photo set")
        r = load_json(path)
        if (
            gi % 5 == 0
            or r["global_index"] != gi
            or r["status"] != "complete"
            or r["image"] != name
        ):
            raise ValueError("non training view")
        items[gi] = (cam, f, r["source_sha256"])
    if set(items) != used:
        raise ValueError("missing camera")
    return items


def prior_sites(sample, last, prior, prod):
    old, digests = st.history(prior, last, prod)
    path = sample / "projection_private.json"
    note = load_json(sample / "summary.json")
    if (
        note["product"] != prod
        or note["code"] != digest(Path(st.__file__))
        or note["exclusions"] != digests
        or note["projection"] != digest(path)
        or note["earlier"] != len(old)
    ):
        raise ValueError("different earlier locations")
    anchors = load_json(path)["records"]
    if not anchors or not all(k["id"] == i for i, k in enumerate(anchors, 1)):
        raise ValueError("sample order")
    return old + anchors, anchors, digests + [digest(path)]


def bind(root, coverage, selection, cache):
    import building_instances as bi

    meta, g, t, reg, lab, ev = cc.zone_summary.verify(root, coverage)
    cams, key, opts, receipts = pp.setup(root, selection, cache)
    probe = load_json(root / "probe/probe.json")
    if (
        probe["binding"] != meta["binding"]
        or probe["selection"] != digest(selection)
        or probe["cache"] != key
        or meta["binding"]["frame_index"]
        != digest(root / "semantic/verified_seg/index.json")
        or len(cams) != len(receipts)
        or any(c[0] % 5 == 0 for c in cams)
    ):
        raise ValueError("different train data")
    v, f, e, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if digest(Path(e["path"])) != meta["binding"]["mesh"]:
        raise ValueError("wrong mesh")
    return meta, g, t, reg, lab, ev, v, f, (cams, cache, key, opts, receipts, probe)


def run(root, coverage, selection, cache, config, out, sample, last, prior):
    import cv2

    cv2.setNumThreads(1)
    if out.exists():
        raise FileExistsError(out)
    opt = options(config)
    prod = digest(root / "product/manifest.json")
    earlier, old, exclude = prior_sites(sample, last, prior, prod)
    meta, g, t, reg, lab, ev, v, f, ctx = bind(root, coverage, selection, cache)
    ok = ground_mask(t, reg, opt["geometry"])
    cells = np.flatnonzero(ok)
    xy = terrain_grid.xy_of(cells, g)
    face = t["face"][ok]
    groups = tags(reg[ok], lab[ok])
    use = st.available(xy, face, earlier, opt["exclusion_m"]) & ~pp.split(
        xy, opt["split"]
    )
    take = st.draw_pool(groups, use, opt)
    if not len(take):
        raise ValueError("no eligible ground")
    n = len(take)
    # Historical locations are scored separately and never enter selection.
    ids = np.r_[face[take], [p["face"] for p in old]]
    xyz = np.vstack(
        [np.c_[xy[take], t["top"][ok][take]], np.array([p["xyz"] for p in old])]
    )
    normals = cc.surface_pairs.check_xyz(v[f[ids]].astype(float), xyz)
    so = opt["sight"]
    print("pool", n, flush=True)
    views = cc.sightlines(xyz, ids, normals, ctx[0], cc.scene(v, f), so)
    vectors, sources, pooled = gather(views, *ctx, so["max_views"])
    usable = (sources >= 0).sum(1) >= so["min_views"]
    sel = representatives(xyz[:n], ids[:n], groups[take], pooled[:n], usable[:n], opt)
    if (
        len(sel) < 2
        or sel.max() >= n
        or not usable[sel].all()
        or len(np.unique(ids[sel])) != len(sel)
        or pp.split(xyz[sel], opt["split"]).any()
    ):
        raise ValueError("bad training cell selection")
    dmin = cKDTree(xyz[sel, :2]).query(xyz[sel, :2], k=2)[0][:, 1].min()
    close = (
        cKDTree(np.array([a["xyz"][:2] for a in earlier])).query(xyz[sel, :2])[0].min()
    )
    if dmin < opt["training_spacing_m"] or close < opt["exclusion_m"]:
        raise ValueError("spacing violation")
    selected = []
    used = set()
    print("eligible", int(usable[:n].sum()), "selected", len(sel), flush=True)
    for j, i in enumerate(sel):
        pair = []
        for k, (_, gi, _, uv, mpp) in enumerate(views[i]):
            if sources[i, k] >= 0 and len(pair) < 2:
                pair.append(dict(gi=gi, uv=uv, mpp=mpp))
                used.add(gi)
        if len(pair) != 2:
            raise ValueError("missing training examples")
        selected.append(
            dict(id=j + 1, face=int(ids[i]), xyz=xyz[i].tolist(), pair=pair)
        )
    items = photos(root, ctx[4], ctx[0], used)
    print("training cameras", len(items), flush=True)
    out.mkdir(parents=True)
    plates = proposal_cards.draw(out, items, selected, size=opt["view_width"])
    path = out / "train_private.json"
    publish(path, dict(records=selected))
    zi = out / "train_private.npz"
    flat = cells[take][sel]
    idx = np.r_[sel, np.arange(n, len(xyz))]
    row, col, inside = terrain_grid.locations(xyz[n:, :2], g)
    if not inside.all() or not np.array_equal(t["face"][row, col], ids[n:]):
        raise ValueError("review point moved")
    np.savez_compressed(
        zi,
        ids=ids[idx],
        xyz=xyz[idx],
        features=vectors[idx],
        sources=sources[idx],
        pooled=pooled[idx],
        groups=groups[take][sel],
        baseline=np.r_[lab.ravel()[flat], lab[row, col]],
        ground_ok=np.r_[np.ones(len(sel), bool), ok[row, col]],
    )
    info = dict(
        code=digest(Path(__file__)),
        context=digest(Path(cc.__file__)),
        features=digest(Path(pp.__file__)),
        photo_code=digest(Path(proposal_cards.__file__)),
        split="train",
        classes=meta["classes"],
        product=prod,
        frames=len(ctx[0]),
        selection=digest(selection),
        fit_cameras=len(items),
        config=digest(config),
        options=opt,
        exclusions=exclude,
        excluded_locations=len(earlier),
        sample=digest(sample / "summary.json"),
        earlier_checks=len(old),
        train_examples=len(sel),
        min_spacing_m=float(dmin),
        min_separation_m=float(close),
        ground_grid_counts=np.bincount(lab[ok], minlength=8).tolist(),
        pool=n,
        eligible=int(usable[:n].sum()),
        counts=np.bincount(groups[take][sel], minlength=9)[1:].tolist(),
        photos=plates,
        points=digest(path),
        vectors=digest(zi),
        note="Ground-supported training examples from frozen spatial fit cells only, first-hit visible. No previous photo readings or validation images in the library. Fit examples precede review locations in the private table. The screening order is hidden on plates.",
    )
    publish(out / "summary.json", info)
    print("examples", info["train_examples"], "min separation", float(close))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root coverage selection cache config out sample last".split():
        p.add_argument(k, type=Path)
    p.add_argument("prior", nargs="+", type=Path)
    run(**vars(p.parse_args()))
