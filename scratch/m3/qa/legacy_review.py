"""Reconcile an incomplete legacy inventory against a finished coarse product.

All sites are on unmodified current faces. The legacy layer is used only to
define reporting strata and never supplies geometry, heights or labels.
"""

import argparse
from pathlib import Path

import numpy as np

from scratch.m3.qa import (
    body_profiles as bp,
    core_checkpoints as ck,
    roof_spread,
    zone_summary as zs,
)
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def partition(old, region, candidate, objects):
    """Count actual overlaps, including one-to-many and unassigned areas."""
    if (
        old.ndim != 2
        or not old.size
        or any(
            a.shape != old.shape or a.dtype.kind not in "iu" or a.min() < 0
            for a in (old, region, candidate, objects)
        )
        or np.any((objects > 0) & (candidate == 0))
    ):
        raise ValueError("unbound inventory grid")
    core = (region & 3) == 3
    records = []
    for oid in np.unique(old[core & (old > 0)]):
        mask = core & (old == oid)
        c, o = candidate[mask], objects[mask]
        records.append(
            dict(
                legacy=int(oid),
                cells=int(mask.sum()),
                candidates=ck.positive(c),
                official=ck.positive(o),
                assigned=int((o > 0).sum()),
                rejected=int(((o == 0) & (c > 0)).sum()),
                no_candidate=int((c == 0).sum()),
            )
        )
    missing = ck.positive(candidate[core & (old == 0)])
    return records, missing


def median(v):
    finite = v[np.isfinite(v)]
    return float(np.median(finite)) if len(finite) else None


def select(mask, faces, radius):
    """Use the largest component's interior and then up to four spaced sites."""
    if (
        mask.shape != faces.shape
        or mask.ndim != 2
        or mask.dtype != bool
        or faces.dtype.kind != "i"
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("invalid sample geometry")
    first = bp.middle(mask & (faces >= 0))
    if first is None:
        return [None] * 5
    return [first[0], *roof_spread.spread(mask & (faces >= 0), faces, first[0], radius)]


def place_probes(g, old, plan, prev):
    lookup = {}
    for p, q in zip(plan["probes"], prev["probes"], strict=True):
        if not (p["index"] == q["index"] and p["key"] == q["key"]):
            raise ValueError("checkpoint order changed")
        if q["zone"] != "EC":
            continue
        x, y, _ = p["xyz"]
        i, j = np.floor((np.array([x, y]) - [g["x0"], g["y0"]]) / g["step"]).astype(int)
        if not (0 <= j < g["ny"] and 0 <= i < g["nx"]):
            raise ValueError("checkpoint outside grid")
        oid = int(old[j, i])
        lookup.setdefault(oid, []).append(
            {
                k: q[k]
                for k in (
                    "index",
                    "key",
                    "role",
                    "class_id",
                    "object",
                    "candidate",
                    "evidence",
                    "val_photos",
                )
            }
        )
    return lookup


def run(root, coverage, history, plan, prior, options, dest):
    if dest.exists():
        raise FileExistsError(dest)
    snap = load_json(prior)
    ref = ck.read_plan(plan, snap["plan"], coverage)
    prev = ck.evaluate(root, coverage, ref, history)
    if prev != snap["report"]:
        raise ValueError("checkpoint baseline changed")
    _, g, t, reg, lab, ev = zs.verify(root, coverage)
    meta = load_json(history / "audit_grid.json")
    with np.load(history / "buildings.npz") as a:
        old = a["obj"]
    face = t["face"]
    with (
        np.load(root / "bodies/cores.npz") as c,
        np.load(root / "product/faces.npz") as z,
    ):
        cand = np.where(face >= 0, c["candidate"][face], 0)
        obj = np.where(face >= 0, z["building_instance_id"][face], 0)
    records, uncovered = partition(old, reg, cand, obj)
    checks = place_probes(g, old, ref, prev)
    spacing = load_json(options)["spacing"]
    points = []
    site_ids = set()
    inside = (reg & 3) == 3
    step = g["step"]

    def sample(key, mask):
        slots = []
        for ix, ij in enumerate(select(mask, face, spacing / step)):
            if ij is None:
                slots.append(None)
                continue
            j, i = ij
            xy = bp.xy_of(np.array([j * g["nx"] + i]), g)[0]
            name = f"{key}-{ix}"
            loc = int(face[j, i])
            if loc < 0 or not np.isfinite(t["top"][j, i]):
                raise ValueError("missing current surface")
            points.append(
                dict(id=name, face=loc, xyz=[*map(float, xy), float(t["top"][j, i])])
            )
            slots.append(
                dict(
                    id=name,
                    label=int(lab[j, i]),
                    evidence=int(ev[j, i]),
                    candidate=int(cand[j, i]),
                    official=int(obj[j, i]),
                    repeat=ij in site_ids,
                )
            )
            site_ids.add(ij)
        return slots

    for row in records:
        oid = row["legacy"]
        expected = prev["historical"][str(oid)]
        if (
            row["cells"] != expected["cells"]
            or row["candidates"] != expected["candidates"]
            or row["official"] != expected["objects"]
        ):
            raise ValueError("legacy comparison drift")
        mask = inside & (old == oid)
        ht = t["top"][mask] - t["terrain"][mask]
        row.update(
            status=meta["buildings"]["table"][str(oid)]["status"],
            probes=checks.get(oid, []),
            labels=expected["labels"],
            median_abs_delta_z_m=expected["median_abs_delta_z_m"],
            relative_median_m=median(ht),
            height_known=int(np.isfinite(ht).sum()),
            sites=sample(f"H{oid:02}", mask),
        )
    water = []
    for row in records:
        oid = row["legacy"]
        subset = inside & (old == oid) & (lab == 6)
        if subset.any():
            h = t["top"][subset] - t["terrain"][subset]
            water.append(
                dict(
                    legacy=oid,
                    cells=len(h),
                    height_known=int(np.isfinite(h).sum()),
                    relative_median_m=median(h),
                    sites=sample(f"W{oid:02}", subset),
                )
            )
    all_cand = ck.positive(cand[inside])
    summary = dict(
        code=digest(Path(__file__)),
        product=prev["product"],
        plan=snap["plan"],
        prior=digest(prior),
        legacy=ref["source"]["historic"],
        step_m=step,
        spacing_m=spacing,
        classes=load_json(root / "product/manifest.json")["classes"] + ["missing"],
        core_candidates=all_cand,
        cells_outside_legacy_by_candidate=uncovered,
        probes_outside_legacy=checks.get(0, []),
        records=records,
        water_overlap=water,
        note="Legacy IDs are automatic, incomplete and not independent. EC top-view cells only. No fitting, relabeling or object change. Five slots per footprint, null when unavailable. Water subsets are separate diagnostics. Repeated locations are flagged. Missing terrain excluded from height medians.",
    )
    dest.mkdir(parents=True)
    publish(dest / "summary.json", summary)
    publish(
        dest / "anchors_private.json",
        dict(
            product=prev["product"],
            sources=digest(dest / "summary.json"),
            points=points,
        ),
    )
    print(
        len(records), "intersections", len(points), "sites", len(site_ids), "distinct"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["root", "coverage", "history", "plan", "prior", "options", "dest"]:
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
