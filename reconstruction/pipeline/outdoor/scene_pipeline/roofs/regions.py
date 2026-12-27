"""Group roof sheets by exterior reference, retaining every admission decision."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd
from skimage.morphology import disk

from coreio import stats
from .evidence import (
    close_holes,
    components,
    dilation,
    localfit,
    measured_floor,
    profile,
    quant,
    rigid,
    walls,
)


@dataclass(frozen=True)
class _Evidence:
    z: np.ndarray
    surface: np.ndarray
    possible: np.ndarray
    allowed: np.ndarray
    observed: np.ndarray
    points: np.ndarray
    origin: np.ndarray


def _seeds(labels, z, plane, scores, surface, strong, stable):
    candidates = []
    seed = np.zeros_like(surface)
    for index in components(labels, 1000):
        mask = labels == index
        thickness = float(np.max(nd.distance_transform_edt(mask)) * 0.5)
        detail = dict(
            id=index,
            n=int(mask.sum()),
            thickness=thickness,
            z=stats(z[mask]),
            sem=np.mean(scores[:, :, 0][mask] > 0.25),
            measured=np.mean(strong[mask]),
            rigid=np.mean(stable[mask]),
            relative=quant((z - plane["grade"])[mask], 60),
        )
        valid = (
            thickness >= 4
            and detail["sem"] >= 0.56
            and detail["measured"] >= 0.55
            and detail["rigid"] >= 0.57
        )
        if valid and detail["relative"] < 2.65:
            edge = dilation(mask, 3) & ~mask & surface
            valid = edge.sum() > 100 and (z[edge] < quant(z[mask], 20) - 2.65).mean() > 0.18
        detail["seed"] = bool(valid)
        candidates.append(detail)
        if valid:
            seed |= mask
    return seed, candidates


def _evaluate(active, ring, distance, evidence, taken, report, keep):
    z = evidence.z
    fit = localfit(active, ring, z)
    if fit is None:
        report.update(reason="incomplete reference")
        return None
    theta, ref = fit
    report.update(plane=theta, exterior=ref)
    height = z - profile(z, theta)
    raised = evidence.possible & (height >= 2.8) & (height < 115)
    roof = raised & active
    if roof.sum() < active.sum() * 0.84:
        report.update(reason="insufficient relief")
        return None
    roof = nd.binary_propagation(roof, mask=raised & (distance <= 3.5))
    low = evidence.surface & (abs(height) < 1.10)
    roof = keep(roof, 60)
    if not roof.any():
        report.update(reason="small core")
        return None
    area = close_holes(roof, 3) & ~low & evidence.allowed
    rim = area & ~nd.binary_erosion(area, disk(2))
    transition = (nd.distance_transform_edt(~low) <= 5) & rim
    wall, bands = walls(evidence.points, evidence.origin, area, theta)
    edge = nd.binary_dilation(wall, disk(3)) & rim
    report.update(
        height=stats(height[roof]),
        drop_cells=int(transition.sum()),
        wall_bins=bands,
        wall_share=edge.sum() / max(1, rim.sum()),
        raised_cells=int(roof.sum()),
        contaminated=int((roof & evidence.observed).sum()),
        sz=int(rim.sum()),
    )
    if (
        bands < 9
        or edge.sum() < max(24, 0.03 * rim.sum())
        or transition.sum() < max(28, 0.04 * rim.sum())
    ):
        report.update(reason="vertical rim not observed")
        return None
    if (taken & area).any():
        report.update(reason="ambiguous group")
        return None
    report.update(accepted=True)
    return dict(roof=roof, seed=active, area=area, rim=rim, wall=wall, ring=ring, low=low), theta


def plan(d, p, a, xy, origin, *, sheets, keep):
    """Evaluate in stable area order. Only accepted regions reserve their footprint."""
    z = p["z"]
    scores = np.maximum(d["vote"], d["aux"] / 255.0)
    allowed = (a["w"] == 0) & ~a["ambig"]
    surface = p["good"] & np.isfinite(z) & allowed
    stable = rigid(z, surface)
    strong = (d["agree"] >= 2) & (d["num"] >= 3)
    possible = surface & (scores[:, :, 2] < 0.48)
    observed = measured_floor(a)
    labels = sheets(z, possible, 0.72)
    seed, candidates = _seeds(labels, z, p, scores, surface, strong, stable)
    found, outcomes = [], []
    taken = np.zeros_like(surface)
    if not seed.any():
        return [], dict(candidates=candidates, regions=[])

    # Nearby sections can share the exterior reference where the interior is occluded.
    evidence = _Evidence(z, surface, possible, allowed, observed, xy, origin)
    groups, _ = nd.label(dilation(seed, 5))
    for index in components(groups, 1):
        active = seed & (groups == index)
        if not active.any():
            continue
        distance = nd.distance_transform_edt(~active) * 0.5
        low = quant(z[active], 20) - 2.5
        ring = (
            (distance >= 1.6)
            & (distance <= 16)
            & surface
            & observed
            & ~seed
            & (z < low)
            & strong
            & stable
            & (scores[:, :, 2] < 0.4)
            & (scores[:, :, 6] < 0.35)
        )
        report = dict(id=index, cells=int(active.sum()), ring=int(ring.sum()), accepted=False)
        outcomes.append(report)
        result = _evaluate(active, ring, distance, evidence, taken, report, keep)
        if result is not None:
            taken |= result[0]["area"]
            found.append((result, index))
    return found, dict(candidates=candidates, regions=outcomes)
