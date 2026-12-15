"""Explain coarse vehicle candidates absent in the top-view inspector.

Cast only original grid-centre rays at each candidate's own triangles. Read
the full-scene first hit at identical positions. Never synthesize triangles.
"""

from pathlib import Path
from collections import Counter
import argparse

import numpy as np

from scratch.m3.qa import (
    zone_summary as zs,
    instance_scene as original,
    scene_bundle as sb,
)
from scratch.m3.refine import terrain_grid as tg, geometry
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def sample(v, f, g, sky):
    xy = v[:, :2].astype(float)
    base = np.array([g["x0"], g["y0"]])
    size = np.array([g["nx"], g["ny"]])
    q = (xy - base) / g["step"]
    lo = np.floor(q.min(axis=0)).astype(int)
    hi = np.ceil(q.max(axis=0)).astype(int)
    if (lo < 0).any() or (hi > size).any():
        raise ValueError("candidate outside survey grid")
    # Add a guard cell for exact boundaries and float32 input rounding.
    x0, y0 = np.maximum(0, lo - 1)
    x1, y1 = np.minimum(size, hi + 1)
    y, x = np.mgrid[y0:y1, x0:x1]
    flat = (y * g["nx"] + x).ravel()
    face, z = geometry.topdown(geometry.scene(v, f), tg.xy_of(flat, g), sky)
    good = face >= 0
    return flat[good], z[good], face[good]


def analyze(local_z, domain, first, same, kind, eps):
    if (
        local_z.ndim != 1
        or eps < 0
        or not np.isfinite(eps)
        or any(t.shape != local_z.shape for t in (domain, first, same, kind))
        or not np.isfinite(local_z).all()
        or not np.isfinite(first[domain]).all()
        or not np.isin(kind[domain], np.arange(8)).all()
    ):
        raise ValueError("invalid survey hits")
    delta = first - local_z
    if (delta[domain] < -eps).any() or (np.abs(delta[domain & same]) > eps).any():
        raise ValueError("candidate above first hit")
    visible = domain & same
    behind = domain & ~same & (delta > eps)
    tie = domain & ~same & ~behind
    if visible.any():
        reason = "visible"
    elif not len(local_z):
        reason = "no_grid_centre"
    elif not domain.any():
        reason = "outside"
    elif tie.any():
        reason = "ambiguous"
    else:
        reason = "occluded"
    return dict(
        reason=reason,
        solo=len(local_z),
        outside=int((~domain).sum()),
        visible=int(visible.sum()),
        ties=int(tie.sum()),
        cover=np.bincount(kind[behind], minlength=8).tolist(),
        gap_median_m=float(np.median(delta[behind])) if behind.any() else None,
    )


def run(root, coverage, pack, cells, out):
    if out.exists():
        raise FileExistsError(out)
    review = load_json(cells)
    rec = load_json(pack / "report.json")
    book = pack / "data/objects.json"
    m, g, t, reg, lab, ev = zs.verify(root, coverage)
    v, f, p, product = original.load_product(root)
    ids = p["vehicle_candidate_id"]
    rows = load_json(book)["rows"]
    if (
        review["bundle"] != digest(pack / "report.json")
        or digest(book) != rec["catalog"]
        or product != review["product"]
        or rec["product"] != product
        or m["scope"] != "macro7_only"
        or ((ids > 0) & (p["label_id"] != 7)).any()
    ):
        raise ValueError("unbound vehicle list")
    source = {r["code"]: r for r in rows if r["label"] == 7}
    top = np.where(t["face"] >= 0, ids[t["face"]], 0)
    mask = (reg & 1) > 0
    totals = np.bincount(top[mask], minlength=len(source) + 1)
    sky = float(v[:, 2].max() + 50.0)
    # Roundoff guard for two single-precision depth values in the same scene.
    eps = float(
        32 * np.finfo("f4").eps * max(abs(sky), float(np.abs(v[:, 2]).max()), 1.0)
    )
    results = []
    for key, group in sb.groups(ids):
        code = f"V{key:03}"
        old = source[code]
        used, inverse = np.unique(f[group].ravel(), return_inverse=True)
        at, z, member = sample(v[used], inverse.reshape(-1, 3), g, sky)
        domain = mask.flat[at]
        equal = top.flat[at] == key
        one = analyze(z, domain, t["top"].flat[at], equal, lab.flat[at], eps)
        direct = p["evidence_type"][group] == 1
        if (
            len(group) != old["faces"]
            or direct.sum() != old["observed"]
            or one["visible"] != int(totals[key])
            or int((ev.flat[at][domain & equal] == 1).sum())
            != int((p["evidence_type"][t["face"].flat[at][domain & equal]] == 1).sum())
            or one["solo"]
            != one["visible"] + one["outside"] + one["ties"] + sum(one["cover"])
        ):
            raise ValueError("lost candidate samples " + code)
        results.append(
            dict(
                id=code,
                faces=len(group),
                observed_faces=int(direct.sum()),
                observed_solo=int(direct[member[domain]].sum()),
                **one,
            )
        )
    expected = review["counts"]["V"]
    if (
        len(results) != expected["total"]
        or len(results) != len(source)
        or sum(r["visible"] > 0 for r in results) != expected["top"]
        or sum(r["visible"] for r in results) != expected["cells"]
    ):
        raise ValueError("vehicle counts changed")
    summary = {}
    for why in sorted({r["reason"] for r in results}):
        part = [r for r in results if r["reason"] == why]
        summary[why] = dict(
            groups=len(part),
            observed=sum(r["observed_faces"] > 0 for r in part),
            intersections=sum(r["solo"] for r in part),
            outside=sum(r["outside"] for r in part),
            covered=np.sum([r["cover"] for r in part], axis=0).tolist(),
            visible=sum(r["visible"] for r in part),
            ties=sum(r["ties"] for r in part),
        )
    print("reasons", Counter(r["reason"] for r in results), summary, flush=True)
    publish(
        out,
        dict(
            code=digest(Path(__file__)),
            product=product,
            cells=digest(cells),
            grid_step_m=g["step"],
            margin_m=eps,
            summary=summary,
            classes=m["classes"],
            rows=results,
            note="Vehicle candidate by original top-view grid. Counts are candidate-cell pairs. The cover labels describe the first surface only, not what a buried object actually is. No changes to labels, object IDs, surface or area.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "coverage", "pack", "cells", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
