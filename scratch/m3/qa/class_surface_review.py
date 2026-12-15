"""Report one coarse class on the original surface, with location-held-out photos.

The aggregate counts cover every top-view cell of the class. Photographs are a
spatially separated diagnostic subsample. Neither sample nor validation images
are fed back to an estimator. No geometry, class or material is rewritten.
"""

from pathlib import Path
import argparse
import numpy as np
from scipy import ndimage as ndi

from scratch.m3.qa import surface_pairs as sp, unseeded_views as uv, zone_summary as zs
from scratch.m3.refine.terrain_grid import xy_of
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def areas(mask, inside):
    """Rank 4-connected areas separately on either side of the acceptance line."""
    if (
        mask.shape != inside.shape
        or mask.ndim != 2
        or mask.dtype != bool
        or inside.dtype != bool
        or not mask.any()
    ):
        raise ValueError("invalid class footprint")
    ids = np.zeros(mask.shape, np.int32)
    names = []
    for tag, sel in (("K", mask & inside), ("P", mask & ~inside)):
        raw, n = ndi.label(sel)
        sizes = np.bincount(raw.ravel(), minlength=n + 1)
        order = np.argsort(-sizes[1:], kind="stable") + 1
        key = np.zeros(n + 1, int)
        key[order] = np.arange(1, n + 1) + len(names)
        ids[sel] = key[raw[sel]]
        names.extend(f"{tag}{i:02}" for i in range(1, n + 1))
    if (ids > 0).sum() != mask.sum() or ids.max() != len(names):
        raise ValueError("missed area")
    return ids[mask], names


def choose(ids, points, group, paired, old, opt):
    """Round robin over components. Prefer original faces not selected before."""
    n = len(ids)
    if (
        points.shape != (n, 3)
        or group.shape != (n,)
        or paired.shape != (n,)
        or paired.dtype != bool
        or ids.dtype.kind not in "iu"
        or group.dtype.kind not in "iu"
        or (ids < 0).any()
        or (group < 1).any()
        or not np.isfinite(points).all()
        or not np.isfinite(opt["spacing"])
        or opt["spacing"] <= 0
        or not isinstance(opt["per_label"], int)
        or opt["per_label"] < 1
    ):
        raise ValueError("broken sample population")
    rng = np.random.default_rng(opt["seed"])
    seen = {p["face"] for p in old}
    taken = [p["xyz"][:2] for p in old]
    if taken and (np.shape(taken) != (len(old), 2) or not np.isfinite(taken).all()):
        raise ValueError("broken exclusions")
    result = []
    pools = [
        list(rng.permutation(np.flatnonzero(paired & (group == k))))
        for k in np.unique(group[paired])
    ]
    for _ in range(opt["per_label"]):
        for pool in pools:
            while pool:
                i = int(pool.pop())
                pos = points[i, :2]
                if ids[i] in seen or (
                    taken
                    and np.min(np.linalg.norm(np.asarray(taken) - pos, axis=1))
                    < opt["spacing"]
                ):
                    continue
                seen.add(ids[i])
                taken.append(pos)
                result.append(i)
                break
    rng.shuffle(result)
    return result


def metrics(mask, counts, passed, h, z, evidence, original):
    d = uv.distribution(mask, counts, passed)
    finite = h[mask & np.isfinite(h)]

    def q(a):
        return np.percentile(a, [10, 50, 90]).tolist() if len(a) else []

    d.update(
        observed=int((mask & (evidence == 1)).sum()),
        inferred=int((mask & (evidence == 2)).sum()),
        raw_classes=np.bincount(original[mask], minlength=8).tolist(),
        known_ground=len(finite),
        relative_m=q(finite),
        vertical_span_m=float(np.ptp(z[mask])) if mask.any() else None,
    )
    if d["total"] != d["observed"] + d["inferred"]:
        raise ValueError("class has no evidence")
    return d


def run(root, coverage, reference, views, frozen, selection, options, classname, out):
    import cv2
    from scratch.m4 import evaluation
    from scratch.m3.refine.geometry import scene
    from scratch.m3.qa import proposal_cards
    import building_instances as bi

    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    info, g, t, reg, lab, ev = zs.verify(root, coverage)
    if classname not in info["classes"][1:]:
        raise ValueError("not a macro class")
    cl = info["classes"].index(classname)
    product = digest(root / "product/manifest.json")
    prev = load_json(reference / "anchors_private.json")
    if prev["product"] != product or prev["sources"] != digest(
        reference / "summary.json"
    ):
        raise ValueError("inconsistent exclusion set")
    mask = (lab == cl) & ((reg & 1) > 0)
    core = (reg & 2) > 0
    groups, names = areas(mask, core)
    points = np.column_stack((xy_of(np.flatnonzero(mask), g), t["top"][mask]))
    ids = t["face"][mask]
    if np.any(ids < 0):
        raise ValueError("invented surfaces")
    with np.load(root / "product/faces.npz") as f:
        original = f["raw_label_id"][ids]
        n_source = int((f["label_id"] == cl).sum())
        if not np.all(f["label_id"][ids] == cl):
            raise ValueError("source mismatch")
    v, f, entry, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if info["binding"]["mesh"] != digest(Path(entry["path"])):
        raise ValueError("mesh drift")
    normal = sp.check_xyz(v[f[ids]].astype(float), points)
    opt = load_json(options)
    items = evaluation.load(frozen, selection, views, "val")
    counts, pairs = sp.visible(points, ids, normal, items, scene(v, f), opt)
    passed = np.array([bool(p) for p in pairs])
    chosen = choose(ids, points, groups, passed, prev["points"], opt)
    h = t["top"][mask] - t["terrain"][mask]

    def record(which):
        return metrics(which, counts, passed, h, points[:, 2], ev[mask], original)

    zones = {
        "E": record(np.ones(len(ids), bool)),
        "EC": record(core[mask]),
        "outside": record(~core[mask]),
    }
    comp = {k: record(groups == i) for i, k in enumerate(names, 1)}
    for k in ("total", "observed", "inferred", "known_ground", "pair"):
        if (
            sum(d[k] for d in comp.values()) != zones["E"][k]
            or zones["EC"][k] + zones["outside"][k] != zones["E"][k]
        ):
            raise ValueError("counts do not reconcile")
    rows = []
    private = []
    for ordinal, j in enumerate(chosen, 1):
        rows.append(
            dict(
                ordinal=ordinal,
                component=names[groups[j] - 1],
                eligible=int(counts[j, 3]),
                evidence=int(ev[mask][j]),
                height_m=float(h[j]) if np.isfinite(h[j]) else None,
            )
        )
        private.append(
            dict(id=ordinal, face=int(ids[j]), xyz=points[j].tolist(), pair=pairs[j])
        )
    out.mkdir()
    pictures = proposal_cards.draw(out, items, private, size=200) if private else {}
    publish(out / "projection_private.json", dict(records=private, plates=pictures))
    publish(
        out / "summary.json",
        dict(
            code=digest(Path(__file__)),
            pairs_code=digest(Path(sp.__file__)),
            product=product,
            source_faces=n_source,
            top_faces=len(np.unique(ids)),
            class_id=cl,
            classes=info["classes"],
            exclusions=digest(reference / "anchors_private.json"),
            projection=digest(out / "projection_private.json"),
            views=digest(views / "binding.json"),
            split="val",
            n_views=len(items),
            options=opt,
            cell_m2=g["step"] ** 2,
            regions=zones,
            components=comp,
            samples=rows,
            note="K = core, P = periphery. Ranks are local to this class, not area tiles. All effective top cells counted. Height p10/p50/p90 uses known terrain only. Up to per_label eligible sites per component, spaced from earlier controls. No imputation, no extrapolation from selected points.",
        ),
    )
    print(
        len(names),
        "components",
        zones["E"]["pair"],
        "of",
        len(ids),
        "cells paired,",
        len(chosen),
        "sites selected",
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for (
        key
    ) in "root coverage reference views frozen selection options classname out".split():
        a.add_argument(key, type=str if key == "classname" else Path)
    run(**vars(a.parse_args()))
