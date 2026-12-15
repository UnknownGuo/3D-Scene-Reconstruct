"""Screen broad unknown elevated surfaces without using any historical outlines.

Both modes start at the original TRAIN-only survey. Locations for inspection
are independent of the image classifier. No building or shape is added.
"""

import argparse
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scratch.m3.qa import (
    coarse_context as cc,
    context_compare as cmp,
    legacy_review as prior,
)
from scratch.m3.refine.elevated import elevated
from scratch.m3.refine.patch_probe import setup
from scratch.m3.train_workspace import digest
from scratch.m3.rf.solve import load_json, publish


def components(valid, cell, minimum):
    if (
        valid.ndim != 2
        or valid.dtype != bool
        or not np.isfinite([cell, minimum]).all()
        or min(cell, minimum) <= 0
    ):
        raise ValueError("invalid screening grid")
    labels, n = ndi.label(valid)
    pop = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    order = np.argsort(-pop, kind="stable")
    selected = order[pop[order] * cell >= minimum]
    lookup = np.zeros(n + 1, int)
    lookup[1 + selected] = np.arange(1, 1 + len(selected))
    return lookup[labels], int(n)


def population(t, reg, lab, cell, relief, slope, area):
    if (
        not 0 < slope <= 1
        or any(
            t[k].shape != reg.shape
            for k in ("up", "top", "terrain", "spread", "nearest", "face")
        )
        or lab.shape != reg.shape
    ):
        raise ValueError("inconsistent surface inputs")
    high = elevated(
        t["top"], t["terrain"], t["nearest"], t["spread"], (reg & 1) > 0, relief
    )
    valid = high & (lab == 0) & (t["up"] >= slope) & (t["face"] >= 0)
    groups, n = components(valid, cell, area)
    return groups, dict(
        before=n,
        cells_before=int(valid.sum()),
        after=int(groups.max()),
        cells_after=int((groups > 0).sum()),
    )


def screen(root, coverage, options):
    import building_instances as bi

    meta, g, t, reg, lab, ev = cc.zone_summary.verify(root, coverage)
    base = Path(__file__).resolve().parent.parent / "refine"
    rel = load_json(base / "elevated.json")
    slope = load_json(base / "supplement.json")["roof_abs_nz"]
    cell = g["step"] ** 2
    group, stats = population(t, reg, lab, cell, rel, slope, bi.CORE_MIN_M2)
    if not group.max():
        raise ValueError("no large elevated unknown regions")
    settings = dict(
        ground={k: rel[k] for k in ("min_gap_m", "max_nearest_m", "max_spread_m")},
        arm_min=slope,
        area_for_review_m2=bi.CORE_MIN_M2,
        context=digest(options),
        cell_m2=cell,
    )
    links = dict(
        code=digest(Path(__file__)),
        scoring=digest(Path(cc.__file__)),
        product=digest(root / "product/manifest.json"),
        settings=settings,
        stats=stats,
    )
    return meta, g, t, reg, group, links


def plan(root, coverage, options, out):
    if out.exists():
        raise FileExistsError(out)
    _, g, t, reg, group, links = screen(root, coverage, options)
    opts = load_json(options)
    points = []
    records = []
    ht = t["top"] - t["terrain"]
    for code in range(1, int(group.max()) + 1):
        m = group == code
        row = dict(
            id=f"U{code:02}",
            cells=int(m.sum()),
            in_core=int(((reg[m] & 2) > 0).sum()),
            relative_m=np.percentile(ht[m], [10, 50, 90]).tolist(),
            slots=[],
        )
        for k, pt in enumerate(
            prior.select(m, t["face"], opts["spacing_m"] / g["step"])
        ):
            if pt is None:
                row["slots"].append(None)
                continue
            j, i = pt
            name = f"U{code:02}-{k}"
            row["slots"].append(name)
            points.append(
                dict(
                    id=name,
                    face=int(t["face"][j, i]),
                    xyz=[
                        *cc.xy_of(np.array([j * g["nx"] + i]), g)[0].tolist(),
                        float(t["top"][j, i]),
                    ],
                )
            )
        records.append(row)
    out.mkdir(parents=True)
    publish(
        out / "summary.json",
        dict(
            source=links,
            groups=records,
            note="Field of view and classifier results do not affect the positions. The area test selects checks, never building IDs. No new surface.",
        ),
    )
    publish(
        out / "anchors_private.json",
        dict(
            product=links["product"],
            records=digest(out / "summary.json"),
            points=points,
        ),
    )
    print(links["stats"], len(points))


def infer(
    root, coverage, options, out, selection, cache, params, weights, source, device
):
    from common import load_config
    import building_instances as bi
    import cv2

    cv2.setNumThreads(1)
    if out.exists():
        raise FileExistsError(out)
    meta, g, t, reg, group, links = screen(root, coverage, options)
    doc = load_json(source / "summary.json")
    if links != doc["source"]:
        raise ValueError("screen changed")
    cams, token, _, receipts = setup(root, selection, cache)
    ref = load_json(root / "probe/probe.json")
    seg = root / "semantic/verified_seg"
    if (
        ref["binding"] != meta["binding"]
        or ref["cache"] != token
        or ref["selection"] != digest(selection)
        or meta["binding"]["frame_index"] != digest(seg / "index.json")
    ):
        raise ValueError("different training photographs")
    opt = load_json(options)
    names = meta["classes"][1:]
    if set(opt["classes"]) != set(names):
        raise ValueError("incomplete class list")
    mask = group > 0
    index, center = cc.blocks(mask, opt["spacing_m"] / g["step"])
    flat = np.flatnonzero(mask)
    xyz = np.column_stack((cc.xy_of(flat[center], g), t["top"][mask][center]))
    ids = t["face"][mask]
    v, f, entry, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if meta["binding"]["mesh"] != digest(Path(entry["path"])):
        raise ValueError("changed input mesh")
    normal = cc.surface_pairs.check_xyz(v[f[ids[center]]].astype(float), xyz)
    views = cc.sightlines(xyz, ids[center], normal, cams, cc.scene(v, f), opt)
    counts = np.array([len(r) for r in views])
    print(
        "cells", len(ids), "sites", len(center), "sightlines", counts.sum(), flush=True
    )
    photos = Path(load_config()["project"]["photo_root"])
    media = cc.images(
        views, {c[0]: c for c in cams}, seg, receipts, photos, opt["windows_m"]
    )
    files, keys, scores = cc.predict(media, names, opt, params, weights, device)
    votes = cc.votes(keys, scores, counts, opt, len(names))
    whole = cmp.reconcile(votes[index], ids, t["face"][~mask & (t["face"] >= 0)])
    if (
        links["code"] != digest(Path(__file__))
        or links["scoring"] != digest(Path(cc.__file__))
        or digest(options) != links["settings"]["context"]
    ):
        raise ValueError("changed definitions")
    out.mkdir(parents=True)
    values = out / "scores_private.npz"
    np.savez_compressed(
        values,
        index=index,
        flat=flat,
        center=center,
        keys=keys,
        scores=scores,
        counts=counts,
        votes=votes,
        whole=whole,
    )
    publish(
        out / "sources_private.json",
        dict(views=[[[gi, pos, mpp] for _, gi, _, pos, mpp in v] for v in views]),
    )
    rows = []
    for k, prev in enumerate(doc["groups"], 1):
        m = group[mask] == k
        if prev["id"] != f"U{k:02}" or prev["cells"] != int(m.sum()):
            raise ValueError("unknown patch order")
        rows.append(
            dict(
                id=prev["id"],
                cell_votes=np.bincount(whole[m], minlength=8).tolist(),
                core_votes=np.bincount(
                    whole[m & ((reg[mask] & 2) > 0)], minlength=8
                ).tolist(),
            )
        )
    data = dict(
        source=digest(source / "summary.json"),
        product=links["product"],
        split="train",
        selection=digest(selection),
        code=links["code"],
        scores=digest(values),
        sources=digest(out / "sources_private.json"),
        model_files=files,
        classes=["unresolved", *names],
        groups=rows,
        frames=len(cams),
        sites=len(center),
        sightlines=int(counts.sum()),
        images=len(keys),
        total=np.bincount(whole, minlength=8).tolist(),
        note="Multiscale photo context, no relabeling or extra objects. Unresolved includes shared faces extending beyond screened cells.",
    )
    publish(out / "summary.json", data)
    print(data["total"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode, extra in (
        ("plan", ""),
        ("infer", "selection cache params weights source"),
    ):
        parser = sub.add_parser(mode)
        for k in ("root coverage options out " + extra).split():
            parser.add_argument(k, type=Path)
        if mode == "infer":
            parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    kw = vars(p.parse_args())
    (plan if kw.pop("mode") == "plan" else infer)(**kw)
