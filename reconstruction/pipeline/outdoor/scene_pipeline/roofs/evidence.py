"""Array-only roof evidence in a local metric frame, with rows pointing north."""

import numpy as np
from scipy import ndimage as nd
from skimage.morphology import disk

from coreio import stats


def measured_floor(a):
    return np.isin(a["src"], [1, 3])


def dilation(v, k):
    return nd.binary_dilation(v, disk(k))


def close_holes(s, dist):
    return nd.binary_closing(s, disk(dist), border_value=0) | s


def quant(x, p):
    return float(np.percentile(x, p))


def components(label, minimum):
    """Stable size order preserves the first claim on overlapping footprints."""
    counts = np.bincount(label.ravel())
    return [int(i) for i in np.argsort(-counts, kind="stable") if i and counts[i] >= minimum]


def _estimate_plane(design, heights, fit):
    """Score hypotheses on fitting bins only. Preserve the deterministic sampling order."""
    rng = np.random.default_rng(7315)
    sample = np.flatnonzero(fit)
    subset = rng.choice(sample, size=(104, 3), replace=True)
    good = np.abs(np.linalg.det(design[subset])) > 12
    if not good.any():
        return None
    ids = subset[good]
    planes = np.linalg.solve(design[ids], heights[ids, None]).reshape(-1, 3)
    planes = planes[np.linalg.norm(planes[:, :2], axis=1) < 0.20]
    if not len(planes):
        return None
    residuals = np.abs(design[sample] @ planes.T - heights[sample, None])
    robust = np.mean(np.minimum(residuals, 0.52), axis=0)
    theta = planes[np.argmin(robust)]
    for _ in range(4):
        ok = fit & (abs(design @ theta - heights) < 0.60)
        if ok.sum() < max(30, 0.5 * fit.sum()):
            return None
        theta = np.linalg.lstsq(design[ok], heights[ok], rcond=None)[0]
    if np.linalg.norm(theta[:2]) > 0.20:
        return None
    return theta, ok


def localfit(mask, ring, z, spacing=0.5):
    """Thin exterior samples by spatial bin and check a separate set of bins."""
    y, x = np.where(ring)
    if len(x) < 180:
        return None
    rows, cols = np.where(mask)
    yc, xc = np.mean(rows), np.mean(cols)
    keys = np.stack((x // 3, y // 3), axis=1)
    _, idx = np.unique(keys, axis=0, return_index=True)
    y, x = y[idx], x[idx]
    if len(x) < 52:
        return None
    design = np.stack((spacing * (x - xc), spacing * (y - yc), np.ones(len(x))), axis=1)
    test = (x // 3 + y // 3 * 7) % 4 == 1
    fit = ~test
    if min(test.sum(), fit.sum()) < 12:
        return None
    heights = z[y, x].astype(float)
    result = _estimate_plane(design, heights, fit)
    if result is None:
        return None
    theta, ok = result
    errors = abs(design @ theta - heights)[test]
    angles = (np.arctan2(design[ok, 1], design[ok, 0]) + np.pi) % (2 * np.pi)
    hits = len(np.unique((angles * 12 / (2 * np.pi)).astype(int)))
    angles.sort()
    gap = np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max()
    fraction = np.mean(errors < 0.60)
    if hits < 5 or gap > np.pi * 1.05 or np.median(errors) > 0.38 or fraction < 0.60:
        return None
    intercept = theta[2] - (xc + 0.5) * spacing * theta[0] - (yc + 0.5) * spacing * theta[1]
    return np.r_[theta[:2], intercept], dict(
        bins=len(x),
        fit=int(ok.sum()),
        test=int(test.sum()),
        sectors=hits,
        largest_gap_deg=float(np.degrees(gap)),
        deviation=stats(errors),
        accepted_fraction=fraction,
    )


def profile(arr, t, spacing=0.5):
    y, x = np.ogrid[: arr.shape[0], : arr.shape[1]]
    return (x + 0.5) * (t[0] * spacing) + (y + 0.5) * (t[1] * spacing) + t[2]


def rigid(z, g):
    """Check local continuity through second differences on both grid axes."""
    count = np.zeros_like(z, "u1")
    for axis in (0, 1):
        inner = np.s_[1:-1, :] if axis == 0 else np.s_[:, 1:-1]
        delta = np.diff(z, n=2, axis=axis)
        valid = nd.minimum_filter1d(g.astype("u1"), 3, axis=axis)
        count[inner] += valid[inner] & (abs(delta) < 0.32)
    return count > 0


def walls(xyz, origin, geo, theta):
    """Accumulate vertical bands on the boundary with bounded point-cloud memory."""
    h, w = geo.shape
    near = dilation(geo, 4) & ~nd.binary_erosion(geo, disk(4))
    flags = np.zeros(geo.size, dtype=np.uint16)
    for offset in range(0, len(xyz), 400000):
        block = xyz[offset : offset + 400000]
        ix = np.floor((block[:, 0] - origin[0]) * 2).astype(np.int32)
        iy = np.floor((block[:, 1] - origin[1]) * 2).astype(np.int32)
        ok = (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
        ids = iy[ok] * w + ix[ok]
        close = near.ravel()[ids]
        if not close.any():
            continue
        points = block[ok][close]
        height = (
            points[:, 2]
            - (points[:, 0] - origin[0]) * theta[0]
            - (points[:, 1] - origin[1]) * theta[1]
            - theta[2]
        )
        take = (height > 0.80) & (height < 10.40)
        bits = np.floor((height[take] - 0.80) / 0.60).astype(np.int32)
        np.bitwise_or.at(flags, ids[close][take], (1 << bits).astype(np.uint16))

    # A wall can straddle grid boundaries. Pool each band before counting hits.
    flags = flags.reshape(geo.shape)
    box = np.zeros_like(flags)
    for j in range(16):
        box |= nd.maximum_filter((flags >> j) & 1, 3) << j
    count = np.zeros_like(flags)
    for j in range(16):
        count += (box >> j) & 1
    evidence = near & (count >= 4) & ((box & 7) > 0) & ((box & ~np.uint16(15)) > 0)
    by, bx = np.where(evidence)
    unique = len(np.unique((by // 4) * (w // 4 + 1) + bx // 4))
    return evidence, int(unique)
