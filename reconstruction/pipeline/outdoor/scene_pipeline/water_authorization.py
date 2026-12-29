"""Independent grade support per connected seed and a trace for every W2 claim."""

import numpy as np
from scipy import ndimage as nd

from .water_regions import CROSS, MIN_CELLS, SUPPORT_M

# The original W2 planar slope gate (rise per metre on the half-metre grid).
MAX_TILT = .05
STEP_M = .5
# A group number identifies the reviewed parent. An origin is local to
# that group and names an eligible component of the original parent.
DECISIONS = ('outside projection', 'original seed', 'excluded seed', 'protected',
             'incompatible height', 'unassigned claim', 'insufficient votes',
             'no supported frontier', 'provisional addition', 'returned bed')


def characterize(group, plane, grid, evidence):
    """Fit a specified domain. Classification counts are never elevation samples."""
    valid = group & plane['good'] & np.isfinite(plane['z'])
    y, x = np.where(valid)
    if len(x) < MIN_CELLS:
        return None
    z = plane['z'][valid].astype(np.float64)
    design = np.stack([STEP_M*(x-x.mean()), STEP_M*(y-y.mean()), np.ones(len(x))], axis=1)
    ab = np.linalg.lstsq(design, z, rcond=None)[0]
    trend = design @ ab
    dense = valid & (grid['num'] >= 12) & (grid['agree'] >= 12)
    ratio = evidence['auxiliary'][group] / np.maximum(1, evidence['observations'][group])
    area = int(group.sum())
    return dict(area=area, coverage=len(x)/area, dense=int(dense.sum())/area,
                tilt=float(np.linalg.norm(ab[:2])), span=float(np.ptp(trend)),
                median=float(np.median(z)), p90=float(np.percentile(abs(z-trend), 90)),
                cross_support=float(np.median(ratio)))


def solid_bed(features, stable):
    return (features is not None and not stable and features['dense'] > .80
            and features['tilt'] > .06 and features['span'] > .7
            and features['p90'] < .45 and features['cross_support'] < .10)


def _origins(labels, qualified, clear, candidates):
    """Label extensions once, then select a witnessed contact on each.

    Candidates are already exclusive to one parent. When several of that
    parent's qualified seeds touch the same addition, any one is sufficient
    as a witness. The lowest scan-order ID makes the trace reproducible.
    No flood traverses old water to reach a different seed.
    """
    start = qualified[labels] & clear
    if not (start.any() and candidates.any()):
        return labels
    extra, n = nd.label(candidates, CROSS)
    stop = len(qualified)
    neighbours = nd.minimum_filter(np.where(start, labels, stop), footprint=CROSS,
                                   mode='constant', cval=stop)
    witness = np.full(n+1, stop, labels.dtype)
    touch = candidates & (neighbours < stop)
    np.minimum.at(witness, extra[touch], neighbours[touch])
    witness[witness == stop] = 0
    return np.where(candidates, witness[extra], labels)


def grow(seed, domain, ok, block):
    """Topological primitive for callers that have already validated the seed."""
    labels, count = nd.label(seed & domain & ~block, CROSS)
    eligible = np.bincount(labels.ravel(), minlength=count+1) >= MIN_CELLS
    eligible[0] = False
    free = domain & ok & ~block & ~seed
    return free & (_origins(labels, eligible, ok, free) > 0)


def local_support(seed, candidates, plane, grid, evidence, level):
    """Each component must independently supply the *existing* W2 fit."""
    measured = seed & plane['good'] & np.isfinite(plane['z'])
    labels, count = nd.label(seed, CROSS)
    qualified = np.zeros(count+1, bool)
    clear = evidence['clear']
    records = []

    def window(data, keys, box):
        return {key:data[key][box] for key in keys}

    for key, box in enumerate(nd.find_objects(labels), 1):
        part = labels[box] == key
        height = window(plane, ('good', 'z'), box)
        density = window(grid, ('num', 'agree'), box)
        rays = window(evidence, ('auxiliary', 'observations'), box)
        fit = characterize(part, height, density, rays)
        support = int((measured[box] & part).sum())
        positive = int((clear[box] & part).sum())
        if fit is None:
            reason = 'insufficient measurements'
        elif fit['tilt'] > MAX_TILT:
            reason = 'slope'
        elif abs(fit['median'] - level) > SUPPORT_M:
            reason = 'height'
        elif not positive:
            reason = 'no corroborated seed'
        else:
            qualified[key] = True
            reason = 'supported'
        records.append(dict(origin=key, cells=int(part.sum()), measured=support,
                            clear=positive, profile=fit, reason=reason))
    owner = _origins(labels, qualified, clear, candidates & clear)
    added = (owner > 0) & candidates
    sizes = np.bincount(owner[added], minlength=count+1)
    for row in records:
        row['added'] = int(sizes[row['origin']])
    return owner, measured, added, records
