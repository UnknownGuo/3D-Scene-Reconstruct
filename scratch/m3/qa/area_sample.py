"""Draw a fixed equal-size probability sample per effective-area zone.

Draw from the *domain*, including holes, before consulting surfaces or labels.
Do not replace unsupported draws. The photo sheets are for model-aided review,
not test data or independent human reference labels.
"""

import argparse
from pathlib import Path

import numpy as np
from scratch.m3.qa import zone_summary as zs
from scratch.m3.refine.terrain_grid import xy_of
from scratch.m3.refine.geometry import scene
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def draw(reg, n, seed):
    if (
        reg.ndim != 2
        or reg.dtype.kind not in "iu"
        or not reg.size
        or reg.min() < 0
        or reg.max() > 7
        or type(n) is not int
        or n < 1
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("invalid region or sample")
    rng = np.random.Generator(np.random.PCG64(seed))
    pools = [np.flatnonzero((reg & 3) == i) for i in (3, 1)]
    if min(map(len, pools)) < n:
        raise ValueError("too few distinct cells")
    take = np.concatenate([rng.choice(group, size=n, replace=False) for group in pools])
    order = rng.permutation(take)
    if len(np.unique(order)) != 2 * n or int(((reg.flat[order] & 2) > 0).sum()) != n:
        raise ValueError("sampled twice or wrong zone")
    return order


def assign(hits, pairs):
    if hits.ndim != 1 or hits.dtype.kind != "b" or hits.sum() != len(pairs):
        raise ValueError("surface accounting")
    mapping = np.full(len(hits), -1, np.int32)
    j = 0
    for i, pair in zip(np.flatnonzero(hits), pairs, strict=True):
        if pair:
            if (
                len(pair) != 2
                or pair[0]["gi"] == pair[1]["gi"]
                or any(int(v["gi"]) % 10 != 5 for v in pair)
            ):
                raise ValueError("not distinct validation images")
            j += 1
            mapping[i] = j
        else:
            mapping[i] = 0
    return mapping


def run(root, coverage, plan, options, views, frozen, selection, out):
    import cv2
    import building_instances as bi
    from scratch.m3.qa import whole_face_validation as wv

    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    conf = load_json(plan)
    opts = load_json(options)
    m, g, t, reg, lab, ev = zs.verify(root, coverage)
    if (
        conf["product"] != digest(root / "product/manifest.json")
        or g["step"] != conf["step_m"]
        or m["classes"][1:] != conf["classes"][1:]
        or conf["zones"] != ["EC", "outside"]
    ):
        raise ValueError("wrong source")
    order = draw(reg, conf["per_zone"], conf["seed"])
    out.mkdir(parents=True)
    path = out / "sample_private.npy"
    np.save(path, order.astype("<i8"))
    print("fixed before projection", len(order), digest(path), flush=True)
    face = t["face"].flat[order]
    surface = face >= 0
    anchor = order[surface]
    positions = np.column_stack((xy_of(anchor, g), t["top"].flat[anchor]))
    ids = face[surface]
    items = wv.pr.evaluation.load(frozen, selection, views, "val")
    v, f, entry, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if (
        m["binding"]["mesh"] != digest(Path(entry["path"]))
        or len(items) != 136
        or any(int(i) % 10 != 5 for i in items)
    ):
        raise ValueError("unbound validation images")
    normals = wv.cr.sp.check_xyz(v[f[ids]].astype(float), positions)
    counts, pairs = wv.cr.sp.visible(positions, ids, normals, items, scene(v, f), opts)
    mapping = assign(surface, pairs)
    private = []
    notes = []
    for j, i in enumerate(np.flatnonzero(surface)):
        if mapping[i] > 0:
            private.append(
                dict(
                    id=int(mapping[i]),
                    face=int(ids[j]),
                    xyz=positions[j].tolist(),
                    pair=pairs[j],
                )
            )
        notes.append(dict(order=int(i + 1), counts=counts[j].tolist()))
    if not private:
        raise ValueError("no reviewable pairs")
    plates = wv.proposal_cards.draw(out, items, private, size=opts["width"])
    visibility = out / "visibility_private.json"
    publish(visibility, dict(records=private, notes=notes))
    pop = [int(np.count_nonzero((reg & 3) == i)) for i in (3, 1)]
    zone = (reg.flat[order] & 2) > 0
    rows = [
        dict(
            order=i + 1,
            zone="EC" if zone[i] else "outside",
            pair=int(mapping[i]),
            predicted=int(lab.flat[k]),
            evidence=int(ev.flat[k]),
        )
        for i, k in enumerate(order)
    ]
    labels_file = out / "labels_private.json"
    publish(labels_file, dict(rows=rows))
    totals = {}
    for z, mask, area in zip(conf["zones"], [zone, ~zone], pop, strict=True):
        totals[z] = dict(
            population=area,
            draws=int(mask.sum()),
            missing=int((mask & ~surface).sum()),
            no_pair=int((mask & (mapping == 0)).sum()),
            paired=int((mask & (mapping > 0)).sum()),
        )
        if not area * (g["step"] ** 2) == m["sky_m2"][z]["total"]:
            raise ValueError("domain mismatch")
    summary = dict(
        plan=digest(plan),
        product=conf["product"],
        coverage=m["coverage"],
        options=digest(options),
        selection=digest(selection),
        views=digest(views / "binding.json"),
        cohort="val",
        n_views=len(items),
        unique_images=len({j["gi"] for r in private for j in r["pair"]}),
        pairing=digest(Path(wv.cr.sp.__file__)),
        drawing=digest(Path(wv.proposal_cards.__file__)),
        code=digest(Path(__file__)),
        order=digest(path),
        visibility=digest(visibility),
        frozen=digest(frozen),
        hidden=digest(labels_file),
        plates=plates,
        width=opts["width"],
        totals=totals,
        seed=conf["seed"],
        note="Uniform cell draw, not a surface-conditioned pool. Two equal sample sizes do not imply equal area weights. All unreplaced draws remain in the denominators. Development validation photos may repeat earlier diagnostic views. No changes to the product.",
    )
    publish(out / "summary.json", summary)
    print(
        "fixed draw",
        totals,
        "paired",
        len(private),
        "unique validation views",
        summary["unique_images"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "root",
        "coverage",
        "plan",
        "options",
        "views",
        "frozen",
        "selection",
        "out",
    ):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
