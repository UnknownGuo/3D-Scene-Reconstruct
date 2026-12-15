"""Report macro semantic coverage for the solid core, E and periphery, without conflating areas."""

import argparse
import csv
from pathlib import Path

import numpy as np

from scratch.m3.qa.scene_bundle import read
from scratch.m3.qa.sample_score import summarize
from scratch.m3.refine import appearance, terrain_grid
from scratch.m3.refine.geometry import grid_data
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def region_codes(grid, masks, fine):
    if np.any(masks["semantic"] & ~masks["E"]):
        raise ValueError("train domain exceeds geometry domain")
    n = round(grid["step"] / fine["step"])
    if terrain_grid.subgrid(grid, n) != fine:
        raise ValueError("mismatched terrain grid")
    # Bit 0 = geometry, 1 = core, 2 = semantic.
    values = sum(
        masks[k].astype(np.uint8) << i for i, k in enumerate(["E", "C", "semantic"])
    )
    return values.repeat(n, axis=0).repeat(n, axis=1)


REGIONS = {
    "E": [1, 3, 5, 7],
    "C": [2, 3, 6, 7],
    "EC": [3, 7],
    "outside": [1, 5],
    "semantic": [5, 7],
    "geometry_only": [1, 3],
    "fringe": [0],
    "whole": list(range(8)),
}


def tally(region, label, ev, weights=None):
    # Index 8 = no surface. Unknown with geometry is 0.
    if (
        len(region) != len(label)
        or len(ev) != len(label)
        or np.any((label < 0) | (label > 8))
        or np.any((ev < 0) | (ev > 2))
        or np.any(((label == 0) | (label == 8)) != (ev == 0))
        or np.any((region < 0) | (region > 7))
    ):
        raise ValueError("inconsistent surface labels")
    j = 27 * region.astype(int) + 3 * label.astype(int) + ev
    return np.bincount(j, weights=weights, minlength=8 * 27).reshape(8, 9, 3)


def group(matrix):
    ans = {}
    for k, codes in REGIONS.items():
        m = matrix[codes].sum(axis=0)
        missing = m[8, 0].item()
        unknown = m[0, 0].item()
        ans[k] = dict(
            total=m.sum().item(),
            hit=m[:8].sum().item(),
            missing=missing,
            unknown=unknown,
            observed=m[:, 1].sum().item(),
            inferred=m[:, 2].sum().item(),
            classes=m[:8].sum(1).tolist(),
            class_evidence=m[:8].tolist(),
        )
    return ans


def footprint(reg, t, a):
    face = t["face"].ravel()
    valid = face >= 0
    lab = np.full(face.shape, 8, dtype=np.int8)
    ev = np.zeros_like(lab)
    lab[valid] = a["label_id"][face[valid]]
    ev[valid] = a["evidence_type"][face[valid]]
    return tally(reg.ravel(), lab, ev)


def surface(b, g, regions, t, a, cutoff):
    lab = a["label_id"]
    ev = a["evidence_type"]
    n = len(lab)
    zone = np.zeros(n, np.uint8)
    areas = np.empty(n, float)
    suspect = np.zeros(n, bool)
    for start in range(0, n, 200000):
        sl = slice(start, start + 200000)
        tri = b.v[b.f[sl]].astype(float)
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        areas[sl] = np.linalg.norm(cr, axis=1) / 2
        x = tri.mean(axis=1)
        u, v, ok = terrain_grid.locations(x[:, :2], g)
        zone[sl] = np.where(ok, regions[u, v], 0)
        rel = x[:, 2] - t["terrain"][u, v]
        suspect[sl] = ok & np.isin(lab[sl], [2, 4, 5]) & (rel > cutoff)
    if np.any(~np.isfinite(areas)) or np.min(areas) <= 0:
        raise ValueError("invalid faces")
    raw = b.data
    stages = [
        ("raw", raw["source_label_id"], raw["source_evidence_type"]),
        ("roof", raw["label_id"], raw["evidence_type"]),
        ("final", lab, ev),
    ]
    byarea = {k: group(tally(zone, label, e, areas)) for k, label, e in stages}
    bycount = group(tally(zone, lab, ev))
    objects = {}
    for k, codes in REGIONS.items():
        take = np.isin(zone, codes)
        objects[k] = dict(suspended_ground_m2=float(areas[take & suspect].sum()))
        for kind, cid in (("building", 1), ("vehicle", 7)):
            ids = raw[kind + "_instance_id"]
            assessed = take & (lab == cid)
            known = assessed & (ids > 0)
            objects[k][kind] = dict(
                total_m2=float(areas[assessed].sum()),
                linked_m2=float(areas[known].sum()),
                unlinked_m2=float(areas[assessed & ~known].sum()),
                intersecting=len(np.unique(ids[known])),
            )
    return byarea, bycount, objects


def spot(spots, b, a):
    src = spots / "spot_checks.csv"
    summary = load_json(spots / "summary.json")
    if digest(src) != summary["csv"] or summary["binding"] != b.binding:
        raise ValueError("spot checks refer to a different surface")
    with src.open() as infile:
        rows = list(csv.DictReader(infile))
    for row in rows:
        i = int(row["face"])
        if (
            i < -1
            or i >= len(b.f)
            or int(row["review"]) != (-1 if i < 0 else int(b.data["label_id"][i]))
        ):
            raise ValueError("first intersection differs")
        row.update(
            final=-1 if i < 0 else int(a["label_id"][i]),
            id=int(row["id"]),
            truth=int(row["truth"]),
            raw=int(row["raw"]),
            review=int(row["review"]),
            signed_m=float(row["signed_m"]) if i >= 0 else None,
        )
    for v in ["raw", "review"]:
        if summarize(rows, v) != summary["scores"]["all"][v]:
            raise ValueError("prior spot scores do not reproduce")
    groups = {"all": rows}
    for k in ("region", "code"):
        for value in sorted(set(r[k] for r in rows)):
            groups[k + "_" + value] = [r for r in rows if r[k] == value]
    return {
        k: {s: summarize(v, s) for s in ["raw", "review", "final"]}
        for k, v in groups.items()
    }


def run(root, coverage, packages, spots, out, cutoff=3.0):
    b = read(root / "bound/mesh_manifest.json", root / "semantic")
    g, t = terrain_grid.load_survey(root / "terrain", b)
    terrain = load_json(root / "terrain/survey.json")
    p = load_json(packages)
    if (
        terrain["coverage"] != digest(coverage / "coverage_masks.npz")
        or p["binding"] != b.binding
        or p["faces"] != len(b.f)
    ):
        raise ValueError("wrong coverage or object packages")
    a = appearance.load(root / "appearance", root / "canopy2", root / "terrain", b)
    regions = region_codes(*grid_data(coverage), g)
    byarea, bycount, objects = surface(b, g, regions, t, a, cutoff)
    sky = group(footprint(regions, t, a) * g["step"] ** 2)
    scores = spot(spots, b, a)
    result = dict(
        binding=b.binding,
        appearance=digest(root / "appearance/appearance.json"),
        packages=digest(packages),
        spot_summary=digest(spots / "summary.json"),
        scores=scores,
        coverage=terrain["coverage"],
        grid=g,
        ground_excess_flag_m=cutoff,
        dtm=terrain["validation"],
        sky_m2=sky,
        triangle_m2=byarea,
        triangles=bycount,
        instances=objects,
        classes=["unknown", *b.table.classes],
        evidence=["unknown", "observed", "inferred"],
        notes=[
            "E and C overlap. outside=E minus C. Semantic is a subset of E.",
            "Sky is the top intersection at fine XY cell centres. Missing is separate from unknown.",
            "All triangle areas are 3D area, assigned by centroid. Whole includes the reconstruction halo.",
            "Instances crossing a boundary are counted in each touched zone. A label does not imply an accepted object.",
            "Elevated ground is flagged for review, not automatically relabelled.",
            "Validation cards are paired point checks, not area estimates or a class-balanced IoU.",
        ],
    )
    if out.exists() and load_json(out) != result:
        raise ValueError("would overwrite audit")
    publish(out, result)
    for key in ["all", "region_L1", "region_L2"]:
        if key in scores:
            print(key, {k: v.get("correct", 0) for k, v in scores[key].items()})
    for key in ("C", "E", "outside"):
        print(
            key,
            {k: v for k, v in sky[key].items() if not k.startswith("class")},
            objects[key],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "coverage", "packages", "spots", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument(
        "--cutoff",
        type=float,
        default=3.0,
        help="m above estimated ground, diagnostic only",
    )
    run(**vars(ap.parse_args()))
