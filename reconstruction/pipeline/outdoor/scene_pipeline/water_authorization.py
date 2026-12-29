"""Independent grade support per connected seed and a trace for every W2 claim."""

import numpy as np
from scipy import ndimage as nd

from coreio import require
from .water_regions import CROSS, MIN_CELLS, SUPPORT_M

# The original W2 planar slope gate (rise per metre on the half-metre grid).
MAX_TILT = .05
STEP_M = .5
# A group number identifies the reviewed parent. An origin is local to
# that group and names an eligible component of the original parent.
DECISIONS = ('outside projection', 'original seed', 'excluded seed', 'protected',
             'incompatible height', 'unassigned claim', 'insufficient votes',
             'no supported frontier', 'provisional addition', 'returned bed')


def check_density(shape, grid):
    """Cloud point counts and agreeing depth views are distinct populations."""
    def check_count(key, maximum):
        a = grid.get(key)
        require(isinstance(a, np.ndarray) and a.shape == shape and a.dtype.kind in 'iu'
                and (a >= 0).all() and (a <= maximum).all(), 'invalid water density ' + key)

    # observation.cloud_grid uses int32, observation.pile uses uint16.
    # Older grids also store counts as int64. Retain the producer ranges.
    check_count('num', np.iinfo(np.int32).max)
    check_count('agree', np.iinfo(np.uint16).max)
    if 'cnt' in grid:
        check_count('cnt', np.iinfo(np.uint16).max)
        require((grid['agree'] <= grid['cnt']).all(), 'water density exceeds depth views')


def check_camera_counts(plane, grid, registered):
    """Upper bound W1 support by registered model images, including non-projecting views."""
    shape = plane['good'].shape
    check_density(shape, grid)
    require((grid['agree'] <= registered).all()
            and ('cnt' not in grid or (grid['cnt'] <= registered).all()),
            'depth support exceeds registered views')
    # Each frame contributes a single classification per cell in votes.
    # The fused point count is independent of this bound.
    v = plane['v']
    require(v.shape == shape+(8,) and v.dtype == np.uint16 and (v <= registered).all(),
            'parent votes exceed registered views')
    total, hidden, seen, near, wet, conflict, first, second = np.moveaxis(v, -1, 0)
    # Parent detectors include positive returns on conflicted frames,
    # unlike the W2 projection. Every source hit is in one of these
    # two disjoint sets and every wet frame has at least one source.
    classified = wet.astype(np.int32) + conflict
    require(np.array_equal(total, hidden.astype(np.int32)+seen)
            and (near <= seen).all() and (classified <= seen).all()
            and (first <= classified).all() and (second <= classified).all()
            and (wet <= first.astype(np.int32)+second).all(),
            'inconsistent parent vote counts')


def check_measurements(plane, grid, *, from_disk=True):
    """Require support for every claimed observation before accepting a disk plan."""
    good, z = plane['good'], plane['z']
    require(good.ndim == 2 and good.dtype == bool and z.shape == good.shape
            and z.dtype.kind == 'f', 'invalid measured heights')
    if from_disk:
        require(np.isfinite(z[good]).all(), 'non-finite measured heights')
    check_density(good.shape, grid)
    # Match domain.grade before its additional outlier filters. Measurements
    # need two source points or two agreeing depth views. Neither implies the other.
    points = grid['num'] >= 2
    require(not (good & ~points & (grid['agree'] < 2)).any(), 'unsupported height')
    if 'f' in grid or 'mid' in grid:
        require('f' in grid and 'mid' in grid, 'incomplete height references')
        f, mid = grid['f'], grid['mid']
        require(f.shape == (3,) + z.shape and mid.shape == z.shape
                and f.dtype.kind == mid.dtype.kind == 'f', 'invalid height references')
        require(np.array_equal(z[good], np.where(points, f[1], mid)[good]),
                'measured height disagrees with source')


def characterize(group, plane, grid, evidence):
    """Fit a specified domain. Classification counts are never elevation samples."""
    fields = (plane['good'], plane['z'], grid['num'], grid['agree'],
              evidence['auxiliary'], evidence['observations'])
    require(group.ndim == 2 and group.dtype == bool and all(a.shape == group.shape for a in fields),
            'expected one sample per water cell')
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
