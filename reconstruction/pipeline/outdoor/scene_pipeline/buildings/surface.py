"""Reclassify supported roof samples and interpolate the occluded floor beneath."""

import numpy as np
from scipy import ndimage as nd

from coreio import require, stats
from .inventory import footprint


def revise_surface(land, p, groups):
    """Return a new grid, per-cell evidence and counts without modifying parent arrays."""
    from core import extend
    from plateaus import dilation, measured_floor, profile
    from spans import cells

    a = {key: value.copy() for key, value in land.items()}
    original = measured_floor(a)
    frozen = (a["w"] > 0) | a["ambig"]
    z = p["z"]
    modified = np.zeros_like(z, bool)
    removed = np.zeros_like(z, bool)
    projected = np.full_like(z, np.nan)
    zones = np.zeros_like(z, bool)
    for records, region, theta in groups:
        valid = region["area"]
        under = cells(footprint(records), z.shape)
        relative = profile(under, theta)
        take = region["roof"] & original & ~frozen & ((z - relative) >= 2.8)
        require(not (take & ~p["good"]).any(), "wrong removal")

        # Preserve measured roof heights in the parent. Only the floor is inferred.
        close = dilation(valid, 8)
        inside = (valid | under) & ((a["src"] == 4) | ((a["src"] == 0) & p["e"]))
        leak = close & (a["src"] == 4) & (a["h"] > relative + 0.65)
        fill = (take | inside | leak) & ~frozen & ~modified
        a["h"][fill] = relative[fill]
        a["a"][fill] = np.nan
        a["src"][fill] = 4
        removed |= take
        modified |= fill
        zones |= under
        projected[fill] = relative[fill]

    preserved = original & ~removed
    require(
        np.array_equal(land["h"][preserved], a["h"][preserved])
        and np.array_equal(land["src"][preserved], a["src"][preserved]),
        "measured height drift",
    )
    require(
        np.array_equal(land["h"][frozen], a["h"][frozen], equal_nan=True)
        and np.array_equal(land["w"], a["w"])
        and np.array_equal(land["level"], a["level"], equal_nan=True),
        "water drift",
    )
    require(
        np.array_equal(measured_floor(a), preserved) and not (frozen & modified).any(),
        "wrong reference",
    )
    require(np.any(preserved), "no external ground")

    a["dist"] = nd.distance_transform_edt(~preserved) * 0.5
    a["dtm"] = extend(a["h"], a["src"] > 0)
    a["r"] = np.where(p["good"], z - a["dtm"], 0)
    ground_class = extend(a["cls"], preserved)
    a["cls"][modified] = ground_class[modified]
    a["cls"][modified & (a["dist"] > 7.0)] = 0
    assets = dict(changes=modified, demoted=removed, projected=projected, section=zones)
    controls = dict(
        withdrawn=int(removed.sum()),
        preserved=int(preserved.sum()),
        replaced_display=int((modified & ~removed).sum()),
        withdrawn_height=stats((z - projected)[removed]),
        external_unchanged=True,
        water_unchanged=True,
    )
    return a, assets, controls
