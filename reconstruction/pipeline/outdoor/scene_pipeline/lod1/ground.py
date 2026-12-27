"""Ground estimation and display fill on the half-metre, north/east indexed grid."""

import numpy as np
from scipy import ndimage as nd

from coreio import require


def _surrounding_plane(roi, valid, scores, surface, base):
    """Fit only when the surrounding support covers the roof from multiple sides."""
    distance = nd.distance_transform_edt(~roi)
    ring = (
        (distance >= 4)
        & (distance <= 19)
        & valid
        & (scores[:, :, 0] < 0.3)
        & (scores[:, :, 2] < 0.34)
        & (scores[:, :, 6] < 0.4)
        & (scores[:, :, 5] < 0.3)
        & (np.abs(base - surface) < 1.0)
    )
    if ring.sum() < 55:
        return None
    y, x = np.where(ring)
    center = np.mean(np.argwhere(roi), 0)
    angles = np.sort(np.arctan2(y - center[0], x - center[1]))
    if np.max(np.diff(np.r_[angles, angles[0] + np.pi * 2])) > np.pi:
        return None

    design = np.stack([(x - center[1]) * 0.5, (y - center[0]) * 0.5, np.ones(len(x))], 1)
    target = surface[ring]
    inliers = np.ones(len(target), bool)
    for _ in range(3):
        plane = np.linalg.lstsq(design[inliers], target[inliers], rcond=None)[0]
        inliers = abs(design @ plane - target) < 0.55
        if inliers.sum() < 24:
            break
    if inliers.sum() < max(0.48 * len(inliers), 24) or np.linalg.norm(plane[:2]) > 0.23:
        return None

    y, x = np.mgrid[0 : len(surface), 0 : surface.shape[1]]
    fitted = (x - center[1]) * 0.5 * plane[0] + (y - center[0]) * 0.5 * plane[1] + plane[2]
    return fitted, plane[:2], int(inliers.sum())


def lower_under_roofs(g, p):
    """Keep the original grade intact and return the revised plane and its evidence."""
    grade = p["grade"].copy()
    surface, good = p["z"], p["good"]
    scores = np.maximum(g["aux"] / 255.0, g["vote"])
    high = (scores[:, :, 0] >= 0.52) & (scores[:, :, 2] < 0.50) & good
    labels, _ = nd.label(nd.binary_closing(high, iterations=3))
    changes = []
    for index, region in enumerate(nd.find_objects(labels), 1):
        if region is None or (labels[region] == index).sum() < 105:
            continue
        area = tuple(slice(max(0, s.start - 25), s.stop + 25) for s in region)
        roi, valid = labels[area] == index, good[area]
        local, base = surface[area], grade[area]
        result = _surrounding_plane(roi, valid, scores[area], local, base)
        if result is None:
            continue
        fitted, slope, support = result
        above = roi & valid & ((local - fitted) > 2.5) & ((local - fitted) < 130)
        if above.sum() < 0.48 * roi.sum():
            continue
        edit = above & (base > fitted + 0.65)
        if edit.any():
            base[edit] = fitted[edit]
            changes.append(
                dict(
                    cells=int(edit.sum()),
                    support=support,
                    slope=slope,
                    height=float(np.median((local - fitted)[above])),
                )
            )
    return dict(p, grade=grade), changes


def validate_land(land):
    """Land and water are exclusive. Measured heights remain tied to their anchors."""
    src = land["src"]
    wet = land["w"] > 0
    observed = np.isin(src, [1, 3])
    require(not (wet & (src > 0)).any(), "land water collision")
    require(np.array_equal(np.isfinite(land["h"]), src > 0), "unknown height")
    require(np.allclose(land["h"][observed], land["a"][observed]), "measured height changed")
    return land


def fill_display(land, plane, *, extend):
    """Fill interior display gaps in-place, excluding water and disputed cells."""
    src = land["src"]
    wet, here = land["w"] > 0, src > 0
    require(here.any(), "no eligible land")
    height = land["h"]
    before = height.copy()
    distance = nd.distance_transform_edt(~here) * 0.5
    safe = plane["e"] & ~here & ~wet & ~land["ambig"]
    inside = nd.binary_fill_holes(here | wet)
    close = (plane["v"][:, :, 0] >= 2) & (distance < 7.0)
    fix = safe & (inside | close)
    if fix.any():
        guide = extend(height, here)
        for _ in range(12):
            smooth = nd.gaussian_filter(guide, 0.94)
            take = fix & (abs(smooth - guide) < 0.7)
            guide[take] = smooth[take]
        height[fix] = guide[fix]
        src[fix] = 4
        land["cls"][fix] = extend(land["cls"], here)[fix]
    require(np.array_equal(before[here], height[here]), "old land moved")
    land["dtm"] = extend(height, src > 0)
    land["r"] = np.where(plane["good"], plane["z"] - land["dtm"], 0)
    return int(fix.sum())
