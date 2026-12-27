"""Test individual roof sections and decide whether a whole group can replace its baseline."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd
import shapely as sh

from .evidence import components, dilation, measured_floor, profile, quant
from .footprints import cells, centres


@dataclass(frozen=True)
class _Support:
    uid: int
    z: np.ndarray
    heights: np.ndarray
    scores: np.ndarray
    measured: np.ndarray


def _rank(parts, scores):
    """Prefer large coherent sheets, using their label as a stable tie breaker."""
    rows = []
    for index in components(parts, 224):
        use = parts == index
        if nd.distance_transform_edt(use).max() < 5.0:
            continue
        if np.mean(scores[..., 0][use] > 0.25) < 0.43:
            continue
        rows.append((index, use.sum()))
    return sorted(rows, key=lambda t: (-t[1], t[0]))


def _section(proposal, strong, support, fit_ridge, volume):
    _, poly, built, report = proposal
    core = strong & built
    if core.sum() < 168:
        return None
    points, z = centres(core), support.z[core]
    bottom = float(np.percentile(support.heights[built], 8)) - 0.09
    top = quant(z, 68)
    if top - bottom < 2.60 or top - bottom > 115:
        return None
    axis = fit_ridge(poly, points, z, bottom)
    try:
        ok = volume(poly, bottom, axis)
    except (ValueError, AssertionError):
        ok = False
    if not ok:
        return None
    inside = support.measured & built
    if inside.sum() > max(4, 0.0025 * built.sum()):
        return None

    spread = quant(abs(z - np.median(z)), 85)
    clipped = bool(built[[0, -1]].any() or built[:, [0, -1]].any())
    ring = dilation(built, 5) & ~built & support.measured
    level = axis["peak"] if axis else top
    record = dict(
        cls="building",
        center=list(poly.centroid.coords[0]),
        polygon=sh.to_geojson(poly),
        top=float(level),
        bottom=bottom,
        area=float(poly.area),
        n=int(core.sum()),
        status="review",
        clipped=clipped,
        score=float(support.scores[..., 0][core].mean()),
        under_ground_fraction=float(inside.sum() / built.sum()),
        flat=float((abs(z - top) < 1.75).mean()),
        extras=[],
        roof_form="ridge" if axis else "level",
        ridge=axis,
        review="roof section supported, structural separation and attributes unverified",
        existence_rule="connected raised section, external floor, vertical wall bands, repeated images",
        support_group=int(support.uid),
    )
    details = dict(
        ground_ring=int(ring.sum()),
        observed_inside=int(inside.sum()),
        top=float(level),
        spread85=spread,
        area=float(poly.area),
        footprint=record["polygon"],
    )
    return record, poly, report, details


def generate(region, normal, uid, z, m, wet, prior, obs, *, ridge, choose_shape, volume, raster):
    """Keep the original group when new sections fail geometry, clearance or coverage."""
    roi, areas = region["roof"], region["area"]
    heights = profile(z, normal)
    measured = obs & ((z - heights) < 1.4) & np.isfinite(z)
    danger = measured | wet
    support = _Support(uid, z, heights, m, measured)

    # A second, stricter pass separates sections with a genuine vertical break.
    parts = ridge.sheets(z, roi, 0.38)
    ranking = _rank(parts, m)
    if not ranking:
        return [], dict(reason="no stable segments")
    old = sh.union_all([sh.from_geojson(t["polygon"]) for t in prior if t["status"] != "candidate"])
    previous = cells(old, z.shape)
    valid = roi & (m[..., 0] >= 0.25) & (m[..., 2] < 0.45)
    initial = (previous & valid).sum() / max(1, valid.sum())
    report = dict(
        original_cover=initial,
        support=int(valid.sum()),
        segments=len(ranking),
        parts=[],
        accepted=False,
    )
    if initial > 0.90 and (obs & valid).sum() < 0.02 * valid.sum():
        report.update(reason="effective original")
        return [], report

    domain = sh.box(0.0, 0.0, z.shape[1] * 0.5, z.shape[0] * 0.5)
    selected, records = sh.Polygon(), []
    for index, count in ranking:
        strong = parts == index
        proposal = choose_shape(strong, areas, danger, selected, domain)
        if proposal is None:
            continue
        result = _section(proposal, strong, support, ridge.fit_ridge, volume)
        if result is None:
            continue
        row, poly, part, details = result
        records.append(row)
        part.update(sheet=int(index), count=int(count), **details)
        report["parts"].append(part)
        selected = selected.union(poly)
    if not records:
        report.update(reason="insufficient accepted sections")
        return [], report

    footprint = cells(selected, z.shape)
    after = float((footprint & valid).sum() / max(1, valid.sum()))
    low_count = int((footprint & measured).sum())
    report.update(new_cover=after, low_pixels=low_count, inside=low_count)
    if (footprint & danger).any() or (raster(selected, z.shape) & wet).any():
        report.update(reason="ground or water conflict")
        return [], report
    if (
        after < 0.82
        or after < initial - 0.01
        or (after - initial < 0.065 and (obs & valid).sum() < 0.04 * valid.sum())
    ):
        report.update(reason="insufficient improvement")
        return [], report
    report.update(accepted=True)
    return records, report


def assess_groups(records, data, grid, plane, land, old, *, generate):
    """Attach a partition decision for every admitted region, including rejected updates."""
    scores = np.maximum(grid["vote"], grid["aux"] / 255.0)
    approved, decisions = [], []
    for (item, normal), uid in records:
        rows, report = generate(
            item,
            normal,
            uid,
            plane["z"],
            scores,
            (land["w"] > 0) | land["ambig"],
            old,
            measured_floor(land),
        )
        report.update(region=uid)
        if rows:
            approved.append((rows, item, normal))
        decisions.append(report)
    data["partition"] = decisions
    return approved, data
