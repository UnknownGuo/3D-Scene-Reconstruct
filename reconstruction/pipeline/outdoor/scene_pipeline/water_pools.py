"""Propose observations on existing W1 bodies, never merge their identities."""

import numpy as np
from scipy import ndimage as nd

from coreio import require
from .water_shores import review_candidate
from .water_regions import ABOVE_M, BELOW_M, CROSS, MIN_CELLS, barriers, voted_water


def veto(plane, water):
    if 'good' in plane or 'z' in plane:
        require('good' in plane and 'z' in plane
                and plane['good'].shape == plane['z'].shape == plane['e'].shape
                and plane['good'].dtype == bool and plane['z'].dtype.kind == 'f',
                'invalid water heights')
    excluded = ~plane['e']
    for key in ('barrier', 'disputed'):
        if key in water:
            field = water[key]
            require(field.shape == excluded.shape and field.dtype == bool, 'invalid water veto')
            excluded |= field
    # Strong but conflicting votes can qualify only for review. W1 did
    # not test those paths. Reapply the same physical cuts on the union
    # without relaxing any existing veto or altering the parent grid.
    if 'good' in plane and 'v' in plane:
        prior = voted_water(plane['v'])
        proposed = review_candidate(plane['v'])
        if (proposed & ~prior).any():
            measured = plane['good'] & np.isfinite(plane['z'])
            excluded |= barriers(prior | proposed, measured, plane['z'])[0]
    return excluded


def incompatible(plane, level):
    """Never use a W2 extension to undo the W1 metric cut."""
    z = plane['z']
    return plane['good'] & (~np.isfinite(z) | (z > level + ABOVE_M) | (z < level - BELOW_M))


def _origins(water, domain):
    wet = water['w'] > 0
    ids = water['body']
    if np.array_equal(ids > 0, wet):
        return ids
    # Historical preview grids may lack IDs. The production reader requires a
    # complete ledger, so these anonymous proposals cannot authorize a write.
    labels, _ = nd.label(domain | wet, CROSS)
    return np.where(wet, labels, 0)


def footprint(plane, water, *, audit=None, protected=None):
    """Before assembly, reserve at most one observation height per cell.

    With the actual protection mask, only unique *reachable* claims can
    authorize additions. An early distance preference is never permission.
    """
    wet = water['w'] > 0
    require(plane['v'].shape == wet.shape + (8,) and plane['v'].dtype == np.uint16
            and plane['e'].shape == wet.shape and plane['e'].dtype == bool
            and water['body'].shape == water['level'].shape == wet.shape
            and water['body'].dtype.kind in 'iu' and np.isfinite(water['level'][wet]).all(),
            'invalid projection grids')
    candidate = review_candidate(plane['v']) & ~wet
    blocked = veto(plane, water)
    if protected is not None:
        blocked |= protected
    free = candidate & ~blocked
    owners = _origins(water, free)
    assigned = np.zeros(wet.shape, 'i')
    levels = np.full(wet.shape, np.nan, 'f')
    records, skipped = [], []
    contested = np.zeros_like(wet)
    def reachable(start, h):
        eligible = free
        if 'good' in plane:
            eligible = free & ~incompatible(plane, h)
        return nd.binary_propagation(start, CROSS, mask=start | eligible) & eligible

    for key in np.unique(owners[wet]).tolist():
        seed = owners == key
        n = int(seed.sum())
        heights = np.unique(water['level'][seed])
        if n < MIN_CELLS or len(heights) != 1 or nd.label(seed, CROSS)[1] != 1:
            why = 'undersized' if n < MIN_CELLS else 'ambiguous or disconnected prior'
            skipped.append(dict(body=key, cells=n, reason=why))
            continue
        code = len(records) + 1
        h = float(heights[0])
        # Track competing claims before selecting any additions. Processing
        # order must not decide which pool receives an ambiguous channel.
        start = seed & ~blocked
        reach = reachable(start, h)
        contested |= reach & (assigned > 0)
        assigned[seed | reach] = code
        records.append(dict(id=code, seed=n, initial=[key], level=h,
                            stable=int((water['w'][seed] == 2).sum())))

    overlap = int(contested.sum())
    if overlap and protected is None:
        # Spend projection work near each seed on either side of a possible
        # later road/solid cut. Use city-block distance only to schedule rays.
        # Equal costs remain unassigned. Never resolve a tie by ID or order.
        best = np.full(wet.shape, np.iinfo(np.int32).max, 'i')
        ties = np.zeros_like(wet)
        for ref in records:
            origin = (owners == ref['initial'][0]) & ~blocked
            if not origin.any():
                continue
            # A nearer but unreachable marker cannot spend another
            # component's observation budget. Recompute instead of storing
            # a full grid per body for the uncommon overlap case.
            claim = contested & reachable(origin, ref['level'])
            if not claim.any():
                continue
            dist = nd.distance_transform_cdt(~origin, metric='taxicab')
            closer = claim & (dist < best)
            ties |= claim & (dist == best)
            ties[closer] = False
            assigned[closer] = ref['id']
            best[closer] = dist[closer]
        contested &= ties
    assigned[contested] = 0
    # Two different relative height limits can also produce adjacent claims
    # without overlap. Keep a dry cut there, then remove orphaned additions.
    border = np.zeros_like(wet)
    for axis in (0, 1):
        view = np.swapaxes(assigned, 0, axis)
        cut = np.swapaxes(border, 0, axis)
        boundary = (view[1:] != view[:-1]) & (view[1:] > 0) & (view[:-1] > 0)
        cut[1:] |= boundary
        cut[:-1] |= boundary
    border |= nd.binary_dilation(wet & (assigned == 0), CROSS)
    assigned[border & ~wet] = 0
    for ref in records:
        mask = assigned == ref['id']
        start = mask & wet & ~blocked
        allowed = mask & ~blocked
        if overlap and 'good' in plane:
            allowed &= wet | ~incompatible(plane, ref['level'])
        connected = nd.binary_propagation(start, CROSS, mask=allowed)
        assigned[mask & ~wet & ~connected] = 0
        use = mask & (wet | connected)
        levels[use] = ref['level']
        ref['support'] = int(use.sum())
    if audit is not None:
        audit.update(overlap=overlap, prior=int(wet.sum()), skipped=skipped, candidates=int(candidate.sum()),
                     vetoed=int((candidate & blocked).sum()), contested=int(contested.sum()),
                     unassigned=int((free & ~contested & (assigned == 0)).sum()),
                     proposed=int((~wet & (assigned > 0)).sum()))
    return assigned, levels, records
