"""Inspect unclaimed building-class surfaces without filling, labeling or refitting.

Select visible components before opening paired validation images. A 2-D
component may touch multiple disconnected roofs or walls. Projected area
only orders inspection, never replaces the 3-D roof seed test.
"""

from pathlib import Path
import argparse
import numpy as np
from scipy import ndimage as ndi
from scratch.m3.qa import roof_spread, body_profiles as bp, building_appearance as look
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def shortlist(mask, cell, limit):
    if (
        mask.ndim != 2
        or mask.dtype != bool
        or not np.isfinite([cell, limit]).all()
        or min(cell, limit) <= 0
    ):
        raise ValueError("invalid component query")
    parts, n = ndi.label(mask)
    counts = np.bincount(parts.ravel(), minlength=n + 1)
    ranks = np.argsort(-counts[1:], kind="stable") + 1
    selected = ranks[counts[ranks] * cell >= limit]
    if not len(selected):
        selected = ranks[:1]
    return parts, n, selected


def samples(mask, face, radius):
    best = bp.middle(mask)
    if best is None or best[2] != 1:
        raise ValueError("must be one connected patch")
    center = best[0]
    slots = [center] + roof_spread.spread(mask, face, center, radius)
    chosen = [p for p in slots if p is not None]
    if len({int(face[k]) for k in chosen}) != len(chosen):
        raise ValueError("duplicate face")
    return chosen


def summarize(ids, cell, ev, high, near, votes):
    if (
        ids.ndim != 1
        or not len(ids)
        or ids.dtype.kind not in "ui"
        or ids.min() < 0
        or ids.max() >= len(ev)
    ):
        raise ValueError("missing source")
    if np.any((votes[ids] < 0) | (votes[ids] > 4)) or not np.all(
        np.isin(ev[ids], [1, 2])
    ):
        raise ValueError("wrong source")
    return dict(
        m2=float(len(ids) * cell),
        observed_m2=float(np.sum(ev[ids] == 1) * cell),
        high_horizontal_m2=float(high[ids].sum() * cell),
        far_m2=float((~near[ids]).sum() * cell),
        appearance_m2=(np.bincount(votes[ids], minlength=5) * cell).tolist(),
        unique_faces=len(np.unique(ids)),
    )


def audit(root, coverage, base, appearance, span, options, out):
    import building_instances as bi

    if out.exists():
        raise FileExistsError(out)
    doc, g, t, reg, lab, ev = bp.zones.verify(root, coverage)
    dir_ = root / "bodies"
    catalog = load_json(dir_ / "catalog.json")
    prod = digest(root / "product/manifest.json")
    controls = load_json(base)
    look_info = load_json(appearance / "summary.json")
    check = load_json(span / "report.json")
    data = bp.bodies.read(root / "bound/mesh_manifest.json", root / "semantic")
    if (
        controls["product"] != prod
        or controls["catalog"] != digest(dir_ / "catalog.json")
        or doc["inputs"]["bodies/catalog.json"] != controls["catalog"]
        or catalog["binding"] != data.binding
        or data.binding != doc["binding"]
        or catalog["sha256"] != digest(dir_ / "cores.npz")
        or catalog["gates"] != digest(Path(bi.__file__))
        or look_info["product"] != prod
        or look_info["sha256"] != digest(appearance / "votes.npz")
        or look_info["code"] != digest(Path(look.__file__))
        or check["product"] != prod
        or check["sha256"] != digest(span / "subset.npz")
    ):
        raise ValueError("stale component inputs")
    with (
        np.load(root / "product/faces.npz") as p,
        np.load(dir_ / "cores.npz") as c,
        np.load(appearance / "votes.npz") as z,
        np.load(span / "subset.npz") as h,
    ):
        labels, source = p["label_id"], p["evidence_type"]
        cand = c["candidate"]
        bp.core.membership(
            catalog["candidates"], labels, cand, p["building_instance_id"]
        )
        votes = np.full(len(labels), -1, np.int8)
        if not np.array_equal(z["faces"], np.flatnonzero(labels == 1)):
            raise ValueError("incomplete feature map")
        votes[z["faces"]] = z["classes"]
        near = h["keep"]
        if near.dtype != bool or near.shape != labels.shape:
            raise ValueError("wrong support mask")
    xyz, area, nz, rel = bp.bodies.geometry(data)
    high = (rel >= bi.CORE_MIN_TOP_RELM) & (nz > bi.ROOF_ABS_NZ)
    face = t["face"]
    raw = (lab == 1) & (cand[face] == 0)
    ids = np.flatnonzero((labels == 1) & (cand == 0))
    cell = g["step"] ** 2
    spacing = load_json(options)["spacing"]
    rows = []
    locations = []
    total = {}
    for name, prefix in (("E", ""), ("EC", "K"), ("outside", "P")):
        mask = raw & np.isin(reg, bp.zones.REGIONS[name])
        stat = (
            summarize(face[mask], cell, source, high, near, votes)
            if mask.any()
            else None
        )
        obj = controls["areas"][name]
        part, n, selected = shortlist(mask, cell, bi.CORE_MIN_M2)
        if (stat["m2"] if stat else 0) != sum(obj["strata_m2"][2]) or n != obj[
            "unseeded_parts"
        ]:
            raise ValueError("footprint drift")
        total[name] = stat
        if not prefix:
            continue
        local = np.zeros_like(mask)
        for i, key in enumerate(selected):
            area_mask = part == key
            if (local & area_mask).any():
                raise ValueError("overlapping components")
            local |= area_mask
            faces = face[area_mask]
            row = summarize(faces, cell, source, high, near, votes)
            label = f"U{prefix}{i + 1:02d}"
            y = xyz[faces, 2] - data.data["local_ground_z"][faces]
            row.update(
                id=label,
                zone=name,
                meets_reference_area=row["m2"] >= bi.CORE_MIN_M2,
                anchors=[],
                relative_height_m=[
                    round(float(p), 2) for p in np.nanpercentile(y, [5, 50, 95])
                ]
                if np.isfinite(y).any()
                else [],
                missing_local_ground_cells=int(np.sum(~np.isfinite(y))),
            )
            for count, (j, x) in enumerate(
                samples(area_mask, face, spacing / g["step"]), 1
            ):
                pos = bp.xy_of(np.array([j * g["nx"] + x]), g)[0].tolist() + [
                    float(t["top"][j, x])
                ]
                aid = f"{label}-{count}"
                locations.append(dict(id=aid, face=int(face[j, x]), xyz=pos))
                row["anchors"].append(aid)
            rows.append(row)
    if len({p["face"] for p in locations}) != len(locations):
        raise ValueError("face sampled more than once")
    out.mkdir()
    publish(out / "anchors_private.json", dict(product=prod, points=locations))
    report = dict(
        code=digest(Path(__file__)),
        product=prod,
        source=digest(base),
        gate=catalog["gates"],
        span=digest(span / "report.json"),
        appearance=digest(appearance / "summary.json"),
        options=digest(options),
        anchors=digest(out / "anchors_private.json"),
        appearance_classes=look_info["classes"],
        high_threshold_m=bi.CORE_MIN_TOP_RELM,
        normal=bi.ROOF_ABS_NZ,
        reference_area_m2=bi.CORE_MIN_M2,
        spread_m=spacing,
        far_m=check["limit_m"],
        unclaimed_faces=len(ids),
        high_horizontal_faces=int(high[ids].sum()),
        strata=total,
        components=rows,
        note="First-hit projections of unclaimed building class only. Per zone inspect all components at the original area reference or the largest if none qualify. Height uses the face centroid over the original local ground. A plan component need not be one object. Not a new gate.",
    )
    publish(out / "summary.json", report)
    print(total, len(rows), len(locations), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root coverage base appearance span options out".split():
        p.add_argument(k, type=Path)
    audit(**vars(p.parse_args()))
