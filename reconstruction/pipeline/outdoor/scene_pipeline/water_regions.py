"""Resolve independently supported, face-connected water components on the vote grid."""

from collections import deque

import numpy as np
from scipy import ndimage as nd

from coreio import require, stats
from .water_crests import ABOVE_M, EDGE_CELLS, crest_cuts
from .water_ledger import REASONS, SHORE_CONTACT_M, check_body_ledger, check_partition, partition_schema
from .water_shores import shore_evidence, visible_dry

# Existing votes.water limits in metres / cells. Distances are on the half-metre grid.
MIN_CELLS = 24
BELOW_M = 1.2
# Legacy support window (m), minimum count, exterior percentile,
# and stable-source cutoffs from votes.water, unchanged.
SUPPORT_M = 1.
MIN_TARGETS = 12
EDGE_PERCENTILE = 18
MIN_STABLE_SUPPORT = 30
MODEL_SHARE = .15
CROSS = nd.generate_binary_structure(2, 1)


def _margin(area, valid, z):
    """Look back along dry cells only, stopping at the first observation."""
    observed = valid & ~area
    height = z.copy()
    for _ in range(EDGE_CELLS - 1):
        step = ~area[1:] & ~observed[1:] & observed[:-1]
        height[1:][step] = height[:-1][step]
        observed[1:] |= step
    return observed, height


def _exposed_profile(area, valid, z):
    """A narrow voted strip that continues the relief of both exposed banks.

    Require direct support in each crossing and check every valid sample
    against both dry margins. A flat strip alone cannot establish a ridge.
    """
    continuation = np.zeros_like(area)
    if not (area.any() and (~area & valid).any()):
        return continuation
    before, h0 = _margin(area, valid, z)
    after, h1 = _margin(area[::-1], valid[::-1], z[::-1])
    after, h1 = after[::-1], h1[::-1]
    for width in range(1, min(EDGE_CELLS, area.shape[0]-2)+1):
        ends = before[:-width-1] & after[width+1:]
        if not ends.any():
            continue
        lo = np.maximum(h0[:-width-1], h1[width+1:]) - ABOVE_M
        hi = np.minimum(h0[:-width-1], h1[width+1:]) + ABOVE_M
        supported = np.zeros_like(ends)
        for j in range(1, width+1):
            sl = slice(j, j+len(ends))
            supported |= valid[sl]
            ends &= area[sl] & (~valid[sl] | ((z[sl] >= lo) & (z[sl] <= hi)))
        for j in range(1, width+1):
            continuation[j:j+len(ends)] |= ends & supported
    labels, count = nd.label(continuation, CROSS)
    if not count:
        return continuation
    ids = np.arange(1, count+1)
    samples = continuation & valid
    span = (nd.maximum(z[samples], labels[samples], ids)
            - nd.minimum(z[samples], labels[samples], ids))
    return np.r_[False, span > ABOVE_M][labels]


def _above_water(ridge, area, measured, z):
    """Veto a local spike between troughs when it is at water level."""
    parts, count = nd.label(area & ~ridge, CROSS)
    if count < 2:
        return ridge
    valid = measured & (parts > 0)
    ids = np.unique(parts[valid])
    medians = np.full(count+1, -np.inf)
    if ids.size:
        medians[ids] = nd.median(z[valid], parts[valid], ids)
    # The minimum-area rule is applied after the veto. A tiny isolated
    # outlier cannot establish a reference level for a neighbouring crest.
    medians[np.bincount(parts.ravel(), minlength=count+1) < MIN_CELLS] = -np.inf
    # A wet endpoint normally vetoes a crest at its own level, even
    # across a wide opening. It cannot speak through a measured higher
    # ridge for a different arm with two verified low shoulders.
    reached = np.zeros_like(ridge)
    veto = np.zeros_like(ridge)
    paired = np.zeros_like(ridge)
    for path, groups, height, known, visible, water, relief in (
            (ridge, parts, z, measured, reached, veto, paired),
            (ridge.T, parts.T, z.T, measured.T, reached.T, veto.T, paired.T)):
        along = np.arange(path.shape[1])
        both = path.copy()
        heights = np.where(known, height, np.inf)
        for step in (1, -1):
            scan = path[:, ::step]
            view = height[:, ::step]
            index = np.maximum.accumulate(np.where(scan, 0, along), axis=1)
            ref = medians[np.take_along_axis(groups[:, ::step], index, axis=1)]
            end = np.take_along_axis(heights[:, ::step], index, axis=1)
            both[:, ::step] &= np.isfinite(ref) & (view > np.maximum(end, ref) + ABOVE_M)
            level = view <= ref + ABOVE_M
            water[:, ::step] |= level
            # A missing return can never be the higher obstruction.
            stop = scan & known[:, ::step] & ~level
            last = np.maximum.accumulate(np.where(stop, along+1, 0), axis=1)
            visible[:, ::step] |= level & (last <= index)
        relief |= both
    return ridge & (~measured | ~veto | (paired & ~reached))


def barriers(area, measured, z):
    """Restrict preliminary cuts to independently viable water components."""
    if not area.any():
        return np.zeros_like(area), np.zeros_like(area)
    heights = np.where(measured, z, 0.).astype(np.float64)
    profile = (_exposed_profile(area, measured, heights)
               | _exposed_profile(area.T, measured.T, heights.T).T)
    ridge, gaps, dry_crest = crest_cuts(area, measured, heights, MIN_CELLS)
    ridge |= profile
    if not ridge.any():
        return ridge, profile
    ridge = profile | _above_water(ridge, area, measured, heights)
    # A local bump below the water tolerance is not a dam. Cut a crest first only
    # when it actually separates wet regions. Other high ground must still pass
    # the absolute height test below. Eight-neighbour dry complements four-neighbour wet.
    regions, count = nd.label(area & ~ridge, CROSS)
    if not ridge.any() or count < 2:
        return gaps, np.zeros_like(area)
    # A tiny trough cannot witness a pool, but it can lie between two
    # barriers jointly separating viable water bodies. Group the cuts
    # for incidence only. Never promote the trough itself to a dam.
    eligible = np.bincount(regions.ravel()) >= MIN_CELLS
    tiny = (regions > 0) & ~eligible[regions]
    # Incidence belongs to the physical ridge. Otherwise a partly
    # voted dam appears to have only one wet neighbour, and the
    # remaining high dry cells can determine that neighbour's level.
    crests, n = nd.label(ridge | tiny | dry_crest, np.ones((3, 3), bool))
    regions[tiny] = 0
    lo = np.full(n+1, count+1)
    hi = np.zeros(n+1, dtype=int)
    for a, b in ((crests, regions), (crests.T, regions.T)):
        for dry, wet in ((a[:, :-1], b[:, 1:]), (a[:, 1:], b[:, :-1])):
            use = (dry != 0) & (wet != 0)
            np.minimum.at(lo, dry[use], wet[use])
            np.maximum.at(hi, dry[use], wet[use])
    cut = ridge & (lo < hi)[crests]
    return cut | gaps, profile & cut


def components(mask, origin=(0, 0)):
    labels, _ = nd.label(mask, CROSS)
    for idx, box in enumerate(nd.find_objects(labels), 1):
        yield tuple(a + s.start for a, s in zip(origin, box)), labels[box] == idx


def _window(origin, local, shape):
    box = tuple(slice(max(0, a-EDGE_CELLS), min(n, a+m+EDGE_CELLS))
                for a, m, n in zip(origin, local.shape, shape))
    offset = tuple(a-s.start for a, s in zip(origin, box))
    use = np.zeros(tuple(s.stop-s.start for s in box), dtype=bool)
    use[tuple(slice(a, a+n) for a, n in zip(offset, local.shape))] = local
    return box, use


def voted_water(votes):
    _, occ, seen, _, wet, bad, sam, ade = votes.transpose(2, 0, 1)
    return ((wet >= 2) & (wet.astype('i')*2 >= seen) & (bad < 2)
            & (occ <= np.maximum(seen, 2)) & ((sam >= 2) | (ade >= 2)))


def _dry_margin(use, dry, accessible):
    """The visible neighbouring ground is context, never a water reading."""
    return nd.binary_dilation(use, CROSS, iterations=EDGE_CELLS, mask=accessible) & dry


def _bank_support(near, domain, adjacent):
    """Return only inliers of a region that reaches opposing dry margins.

    Membership and measurements are different. An unknown cell can be
    inside the already established W1 region, but it never contributes
    a reading. Small disconnected patches cannot share a support count.
    """
    labels, n = nd.label(domain, CROSS)
    hits = np.bincount(labels[near], minlength=n+1)
    size = np.bincount(labels.ravel(), minlength=n+1)
    supported = (hits >= MIN_TARGETS) & (size >= MIN_CELLS)
    paired = np.zeros(n+1, bool)
    for keys, readings, banks in ((labels, near, adjacent), (labels.T, near.T, adjacent.T)):
        # Opposite edges of the same wet run, excluding unobserved ends.
        start = np.diff(np.pad(keys != 0, ((0, 0), (1, 1))).astype(np.int8), axis=1)
        y, x = np.nonzero(start > 0)
        end = np.nonzero(start < 0)[1]
        valid = (x > 0) & (end < keys.shape[1])
        y, x, end = y[valid], x[valid], end[valid]
        spans = banks[y, x-1] & banks[y, end]
        counts = np.pad(readings.cumsum(axis=1), ((0, 0), (1, 0)))
        # Both sides of that strip need a reading within the existing
        # margin width. Different crossings may observe opposite ends.
        keys_at_start = keys[y, x]
        left = counts[y, np.minimum(x+EDGE_CELLS, end)] > counts[y, x]
        right = counts[y, end] > counts[y, np.maximum(end-EDGE_CELLS, x)]
        seen_left = np.bincount(keys_at_start[spans & left], minlength=n+1)
        seen_right = np.bincount(keys_at_start[spans & right], minlength=n+1)
        paired |= (seen_left > 0) & (seen_right > 0)
    return near & (paired & supported)[labels]


def _contacts(use, dry):
    """Only measured exterior neighbours can supply a direct shore height."""
    adjacent = dry & nd.binary_dilation(use, CROSS)
    if adjacent.any():
        adjacent &= ~nd.binary_fill_holes(use, nd.generate_binary_structure(2, 2))
    return adjacent


def _level_banks(use, dry, z, level, accessible):
    """Find a level constraint using the directly observed exterior alone.

    The historic two-cell veto still applies at final confidence assessment.
    A remote return there must not erase a nearer, contradictory bank.
    """
    contacts = _contacts(use, dry)
    bank, _ = shore_evidence(use, contacts, z, level, accessible, contacts)
    return bank


def _bank_below(use, dry, z, h, accessible):
    """Test a bank limit at the surface itself, not at a distant percentile.

    The dry band can guide a trial level but cannot hide contradictory
    contacts. Ask for an actual opposed pair before using any upper bound.
    """
    low = _contacts(use, dry & (z < h-ABOVE_M))
    if not low.any():
        return None
    trial = np.percentile(z[low], EDGE_PERCENTILE)
    bank = _level_banks(use, dry, z, trial, accessible)
    if bank['pairs'] and max(bank['levels']) < h-ABOVE_M:
        return max(bank['levels'])
    return None


def _level_margin(use, inside, dry):
    """Require a measured connection to the actual outside of this pool.

    The broader margin count is a diagnostic. A disconnected sample
    cannot propose a level or trigger a sparse shore rejection.
    """
    direct = _contacts(use, dry)
    if inside.sum() < MIN_TARGETS or not direct.any():
        return direct
    return nd.binary_dilation(direct, CROSS, iterations=EDGE_CELLS-1, mask=dry)


def _proposal(use, inside, edge, z, profiles, dry, accessible, valid):
    """Find one centre for clipping. Do not pull a supported pool up to its dry bank."""
    centre = np.median(z[inside])
    if inside.sum() < MIN_TARGETS and edge.any():
        bank = _level_banks(use, dry, z, centre, accessible)
        if bank['pairs'] and all(abs(c-centre) <= ABOVE_M for c in bank['levels']):
            return centre, inside, False, False
    ceiling = np.percentile(z[edge], EDGE_PERCENTILE) if edge.any() else centre
    targets = inside & (np.abs(z-ceiling) < SUPPORT_M)
    at_slope = (nd.binary_dilation(use, CROSS) & profiles).any()
    base = ceiling
    if inside.sum() >= MIN_TARGETS and (targets.sum() < MIN_TARGETS or at_slope or ceiling >= centre):
        base = centre
        targets = inside & (np.abs(z-base) < SUPPORT_M)
    h = float(np.median(z[targets])) if targets.sum() >= MIN_TARGETS else float(base)
    # A centre above both observed banks can lie between two groups.
    # Only interior samples provide a replacement. The lower group must
    # reach the actual margin of this pool, not just a low inland patch.
    bounded = conflict = False
    upper = _bank_below(use, dry, z, h, accessible)
    if upper is not None:
        near = inside & (z <= upper+ABOVE_M) & (np.abs(z-upper) < SUPPORT_M)
        banks = _contacts(use, dry & (np.abs(z-upper) < SHORE_CONTACT_M))
        support = _bank_support(near, near | (use & ~valid), banks)
        if support.any():
            h = float(np.median(z[support]))
            targets = support
            bounded = True
        else:
            conflict = True
    return h, targets, bounded, conflict


def _retained_level(values):
    """Constrained L1 estimate from the fixed retained observations only.

    A retained return z bounds the level to [z-ABOVE_M, z+BELOW_M].
    Intersect these intervals to account for asymmetric censoring. Do
    not let one extreme shift the median by more than the observed MAD.
    An unsupported fit remains provisional and never triggers another cut.
    """
    centre = float(np.median(values))
    mad = float(np.median(np.abs(values-centre)))
    low = float(values.max())-ABOVE_M
    high = float(values.min())+BELOW_M
    fit = float(np.clip(centre, low, high))
    conflict = low > high or abs(fit-centre) > mad
    if conflict:
        fit = centre
    # Store a level on the accepted side of a tight bound also after the
    # float32 grid conversion. This changes no physical tolerance.
    # The finite, representable proposal bounded every input above.
    stored = np.float32(fit)
    if not conflict and (float(stored) < low or float(stored) > high):
        toward = np.float32(np.inf if float(stored) < low else -np.inf)
        other = float(np.nextafter(stored, toward))
        if low <= other <= high:
            fit = other
    actual = float(np.float32(fit))
    outside = int(np.count_nonzero((values > actual+ABOVE_M) | (values < actual-BELOW_M)))
    # A measured void wider than the upper excursion between two
    # independently supported groups contradicts a single stable fit.
    # It says nothing about a physical dam and does not cut any cell.
    separated = False
    if len(values) >= 2*MIN_TARGETS and np.ptp(values) > ABOVE_M:
        gaps = np.diff(np.sort(values))
        separated = bool((gaps[MIN_TARGETS-1:len(values)-MIN_TARGETS] > ABOVE_M).any())
    evidence = dict(kind='interior_grid', observations=int(values.size),
                    median_m=centre, mad_m=mad, outside=outside, separated=separated,
                    conflict=bool(conflict or outside or separated))
    return fit, evidence


def initial_water(p):
    """Evaluate every surviving component after each removal, including its own level."""
    good, heights, votes = p['good'], p['z'], p['v']
    require(good.ndim == 2 and good.dtype.kind == 'b' and heights.shape == good.shape
            and heights.dtype.kind == 'f' and votes.shape == good.shape + (8,)
            and votes.dtype == np.uint16,
            'inconsistent water evidence grids')
    candidate = voted_water(votes)
    _, _, seen, _, wet, _, sam, ade = votes.transpose(2, 0, 1)
    wet = wet.astype('i')
    measured = good & np.isfinite(heights)
    blocked, profiles = barriers(candidate, measured, heights)
    code = np.zeros(wet.shape, 'u1')
    level = np.full(wet.shape, np.nan, 'f')
    body = np.zeros(wet.shape, 'i')
    records, rejected = [], []
    rejection = np.zeros(wet.shape, 'u1')

    def reject(area, why, region=Ellipsis):
        size = int(area.sum())
        if size:
            target = rejection[region]
            require(not target[area].any(), 'duplicate W1 rejection')
            target[area] = REASONS.index(why)
            rejected.append(dict(cells=size, reason=why))

    reject(blocked & measured, 'elevated barrier')
    reject(blocked & ~measured, 'unknown crest gap')
    pending = deque(components(candidate & ~blocked))
    while pending:
        origin, local = pending.popleft()
        n = int(local.sum())
        if n < MIN_CELLS:
            bounds = tuple(slice(a, a+m) for a, m in zip(origin, local.shape))
            reject(local, 'small component', bounds)
            continue
        box, use = _window(origin, local, wet.shape)
        z, valid = heights[box].astype(float), measured[box]
        inside = use & valid
        # Never borrow a neighbouring pool or a cut crest as independent shore.
        accessible = use | ~candidate[box]
        if not inside.any():
            why = 'non-finite level' if (use & good[box]).any() else 'no interior height support'
            reject(use, why, box)
            continue
        dry = visible_dry(valid, candidate[box], votes[box])
        edge = _level_margin(use, inside, dry)
        h, targets, bounded, conflict = _proposal(use, inside, edge, z, profiles[box], dry, accessible, valid)
        if not (np.isfinite(h) and abs(h) <= float(np.finfo(level.dtype).max)):
            reject(use, 'non-finite level', box)
            continue
        remove = inside & ((z > h+ABOVE_M) | (z < h-BELOW_M))
        if remove.any():
            reject(remove, 'inconsistent level', box)
            blocked[box] |= remove
            # A true split restarts selection per piece. A surviving single
            # piece keeps its mask and has its level refitted once below.
            use &= ~remove
            n = int(use.sum())
            if n < MIN_CELLS:
                reject(use, 'small component', box)
                continue
            parts, count = nd.label(use, CROSS)
            if count > 1:
                sizes = np.bincount(parts.ravel())
                small = use & (sizes[parts] < MIN_CELLS)
                reject(small, 'small component', box)
                use &= ~small
                n = int(use.sum())
                if not n:
                    continue
                if np.count_nonzero(sizes[1:] >= MIN_CELLS) > 1:
                    pending.extend(components(use, tuple(s.start for s in box)))
                    continue
            if not (inside & use).any():
                reject(use, 'no remaining interior height support', box)
                continue
            targets &= use
        # An external percentile cannot by itself establish a water
        # level against conflicting sparse observations. Keep this separate
        # from the asymmetric per-cell clipping test (e.g. a low dry bank).
        if targets.sum() < MIN_TARGETS and edge.any():
            centre = np.median(z[inside & use])
            if not targets.any() or abs(h-centre) > ABOVE_M:
                reject(use, 'shore conflicts with sparse interior', box)
                continue
        # Always derive the signed level from measured survivors. Neither
        # excluded points nor their count may vote for this value.
        h, fit = _retained_level(z[inside & use])
        fit['bank_bound_used'] = bounded
        fit['bank_conflict'] = conflict
        fit['conflict'] |= conflict
        targets = inside & use & (np.abs(z-h) < SUPPORT_M)
        accessible = use | ~candidate[box]
        edge = _dry_margin(use, dry, accessible)
        shore, sectors = shore_evidence(use, dry, z, h, accessible, valid)
        if shore['pairs'] and (h > max(shore['levels'])+ABOVE_M or
                               _bank_below(use, dry, z, h, accessible) is not None):
            fit['bank_conflict'] = fit['conflict'] = True
        first, second = sam[box][use] >= 2, ade[box][use] >= 2
        stable = bool(shore['pairs'] and not fit['conflict']
                      and targets.sum() >= MIN_STABLE_SUPPORT
                      and first.mean() > MODEL_SHARE and second.mean() > MODEL_SHARE)
        key = len(records) + 1
        code[box][use] = 2 if stable else 4
        level[box][use] = h
        body[box][use] = key
        records.append(dict(id=key, level=h, cells=n, source='inferred' if stable else 'temporary',
                            shore=shore, sectors=sectors, sam2=int(first.sum()), ade2=int(second.sum()),
                            positive_views=stats(wet[box][use]), inside_support=int(targets.sum()),
                            edge_support=int(edge.sum()), height_fit=fit))
    un = (wet >= 1) & (wet*3 >= seen) & ~measured & (code == 0)
    data = dict(w=code, body=body, level=level, un=un, barrier=blocked,
                initial_body=body.copy(), rejection=rejection)
    report = dict(bodies=records, rejected=rejected, cells=int((code > 0).sum()),
                  candidates=int(candidate.sum()), blocked=int(blocked.sum()), partition=partition_schema())
    require(report['cells'] + sum(r['cells'] for r in rejected) == report['candidates'],
            'water candidate accounting')
    check_partition(data, report, candidate)
    check_body_ledger(data, records, report['cells'], 'initial')
    return data, report
