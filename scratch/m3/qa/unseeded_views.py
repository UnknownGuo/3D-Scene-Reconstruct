"""Check all unassigned top cells, then draw spatially distinct validation pairs.

No labels are loaded from validation images. Pair eligibility reuses exactly
the geometry and quality criteria from the preceding surface review. The
second sample is balanced by frozen TRAIN appearance, not population weighted.
"""

from pathlib import Path
import argparse
import numpy as np
from scratch.m3.qa import surface_pairs as sp, unseeded_projection as up
from scratch.m3.train_workspace import digest
from scratch.m3.rf.solve import load_json, publish


def choose(ids, points, strata, pairs, controls, opt):
    n = len(ids)
    if (
        points.shape != (n, 3)
        or strata.shape != (n,)
        or len(pairs) != n
        or not np.isfinite(points).all()
        or np.any((strata < 0) | (strata > 4))
        or not (
            np.isfinite(opt["spacing"]) and opt["spacing"] > 0 and opt["per_label"] >= 1
        )
    ):
        raise ValueError("bad review population")
    used = {p["face"] for p in controls}
    taken = [p["xyz"][:2] for p in controls]
    valid = np.array([len(p) == 2 for p in pairs], bool)
    rng = np.random.default_rng(opt["seed"])
    pools = [
        list(rng.permutation(np.flatnonzero(valid & (strata == k)))) for k in range(5)
    ]
    result = []
    for _ in range(opt["per_label"]):
        for k in rng.permutation(5):
            while pools[k]:
                j = int(pools[k].pop())
                if ids[j] in used:
                    continue
                pos = points[j, :2]
                if (
                    taken
                    and np.min(np.linalg.norm(np.asarray(taken) - pos, axis=1))
                    < opt["spacing"]
                ):
                    continue
                result.append(j)
                taken.append(pos)
                used.add(ids[j])
                break
    rng.shuffle(result)
    return result


def distribution(mask, counts, passed):
    if (
        counts.shape != (len(mask), 4)
        or mask.dtype != bool
        or passed.shape != mask.shape
        or passed.dtype != bool
        or np.any(counts < 0)
        or np.any(counts[:, 0] < counts[:, 2])
        or np.any(counts[:, 2] < counts[:, 3])
        or np.any(passed & (counts[:, 3] < 2))
    ):
        raise ValueError("invalid projection count")
    return dict(
        total=int(mask.sum()),
        in_frame=int((mask & (counts[:, 0] > 0)).sum()),
        first=int((mask & (counts[:, 2] > 0)).sum()),
        quality=int((mask & (counts[:, 3] > 0)).sum()),
        at_least_two=int((mask & (counts[:, 3] >= 2)).sum()),
        pair=int((mask & passed).sum()),
    )


def run(root, coverage, source, look, views, frozen, selection, options, out):
    import cv2
    from scratch.m4 import evaluation
    from scratch.m3.refine.geometry import scene
    from scratch.m3.qa import proposal_cards
    import building_instances as bi

    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    doc, g, t, reg, lab, _ = up.bp.zones.verify(root, coverage)
    product = digest(root / "product/manifest.json")
    summary = load_json(source / "summary.json")
    info = load_json(look / "summary.json")
    controls = load_json(source / "anchors_private.json")
    cat = load_json(root / "bodies/catalog.json")
    if (
        summary["code"] != digest(Path(up.__file__))
        or summary["product"] != product
        or controls["product"] != product
        or summary["anchors"] != digest(source / "anchors_private.json")
        or summary["options"] != digest(options)
        or summary["appearance"] != digest(look / "summary.json")
        or info["sha256"] != digest(look / "votes.npz")
        or doc["inputs"]["bodies/catalog.json"] != digest(root / "bodies/catalog.json")
        or cat["sha256"] != digest(root / "bodies/cores.npz")
        or cat["binding"] != doc["binding"]
    ):
        raise ValueError("stale witness inputs")
    opt = load_json(options)
    with np.load(root / "bodies/cores.npz") as c, np.load(look / "votes.npz") as vf:
        cand = c["candidate"]
        strata = np.full(len(cand), -1, np.int8)
        strata[vf["faces"]] = vf["classes"]
    m = (lab == 1) & ((reg & 1) > 0) & (cand[t["face"]] == 0)
    ids = t["face"][m]
    strata = strata[ids]
    points = np.column_stack((up.bp.xy_of(np.flatnonzero(m), g), t["top"][m]))
    verts, faces, entry, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if doc["binding"]["mesh"] != digest(Path(entry["path"])) or np.any(ids < 0):
        raise ValueError("foreign mesh")
    normals = sp.check_xyz(verts[faces[ids]].astype(float), points)
    items = evaluation.load(frozen, selection, views, "val")
    counts, pairs = sp.visible(points, ids, normals, items, scene(verts, faces), opt)
    eligible = np.array([bool(p) for p in pairs])
    core = (reg[m] & 2) > 0
    area = g["step"] ** 2
    zones = {}
    for key, mask in [("EC", core), ("outside", ~core), ("E", np.ones_like(core))]:
        measured = distribution(mask, counts, eligible)
        stats = [distribution(mask & (strata == k), counts, eligible) for k in range(5)]
        if [s["total"] * area for s in stats] != summary["strata"][key][
            "appearance_m2"
        ] or measured["total"] * area != summary["strata"][key]["m2"]:
            raise ValueError("unbalanced review")
        zones[key] = dict(counts=measured, by_appearance=stats)
    components = {}
    index = np.full(m.shape, -1, int)
    index[m] = np.arange(len(ids))
    for key, prefix in (("EC", "K"), ("outside", "P")):
        all_parts, _, selected = up.shortlist(
            m & np.isin(reg, up.bp.zones.REGIONS[key]),
            area,
            summary["reference_area_m2"],
        )
        for i, j in enumerate(selected):
            pm = np.zeros(len(ids), bool)
            pm[index[all_parts == j]] = True
            label = f"U{prefix}{i + 1:02d}"
            components[label] = distribution(pm, counts, eligible)
    if {r["id"]: r["m2"] for r in summary["components"]} != {
        k: v["total"] * area for k, v in components.items()
    }:
        raise ValueError("changed component footprint")
    print(zones["E"]["counts"], flush=True)
    chosen = choose(ids, points, strata, pairs, controls["points"], opt)
    public = []
    private = []
    for i, j in enumerate(chosen, 1):
        private.append(
            dict(id=i, face=int(ids[j]), xyz=points[j].tolist(), pair=pairs[j])
        )
        public.append(
            dict(
                ordinal=i,
                appearance=int(strata[j]),
                region="EC" if core[j] else "outside",
                eligible=int(counts[j, 3]),
            )
        )
    out.mkdir()
    pictures = proposal_cards.draw(out, items, private, size=200) if private else {}
    publish(out / "projection_private.json", dict(records=private, plates=pictures))
    report = dict(
        code=digest(Path(__file__)),
        pairs_code=digest(Path(sp.__file__)),
        product=product,
        population=digest(source / "summary.json"),
        projection=digest(out / "projection_private.json"),
        views=digest(views / "binding.json"),
        split="val",
        n_views=len(items),
        options=opt,
        cell_m2=area,
        classes=info["classes"],
        regions=zones,
        components=components,
        samples=public,
        note="All unassigned building-class top cells screened at fixed quality. Samples grouped by TRAIN appearance, balanced with spacing from each other and from the preselected check locations. The projection can be wrong even when it hits the same mesh face. Not a frequency estimate or new training input.",
    )
    publish(out / "summary.json", report)
    print(len(chosen), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root coverage source look views frozen selection options out".split():
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
