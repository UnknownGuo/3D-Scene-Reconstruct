"""Resolve independently supported, face-connected water components on the vote grid."""

from collections import deque

import numpy as np
from scipy import ndimage as nd

from coreio import require, stats
from .water_ledger import SHORE_CONTACT_M, SHORE_SPAN_M, check_body_ledger

# Existing votes.water limits in metres / cells. Distances are on the half-metre grid.
MIN_CELLS = 24
ABOVE_M = .47
BELOW_M = 1.2
EDGE_CELLS = 3
CONTACT_CELLS = 2
# Legacy support window (m), minimum count, exterior percentile, sector
# sampling and stable-source cutoffs from votes.water, unchanged.
SUPPORT_M = 1.
MIN_TARGETS = 12
EDGE_PERCENTILE = 18
SECTORS = 8
MIN_CONTACTS = 8
MIN_STABLE_SUPPORT = 30
MODEL_SHARE = .15
CROSS = nd.generate_binary_structure(2, 1)


def _crest(z, active):
    """Measured runs with a drop at *both* ends. Gaps cannot witness a drop."""
    if z.shape[1] < 3:
        return np.zeros_like(active)
    diff = np.diff(z, axis=1)
    pair = active[:, 1:] & active[:, :-1]
    joined = pair & (np.abs(diff) <= ABOVE_M)
    # Mark the endpoints of each run independently on a scan line.
    start = np.ones_like(active)
    end = np.ones_like(active)
    start[:, 1:] = end[:, :-1] = ~joined
    ix = np.arange(z.shape[1])
    left = np.maximum.accumulate(np.where(start, ix, 0), axis=1)
    right = np.minimum.accumulate(np.where(end, ix, z.shape[1]-1)[:, ::-1], axis=1)[:, ::-1]
    row = np.arange(z.shape[0])[:, None]
    before = np.maximum(0, left-1)
    after = np.minimum(z.shape[1]-1, right+1)
    return (active & active[row, before] & active[row, after]
            & (z[row, left] > z[row, before] + ABOVE_M)
            & (z[row, right] > z[row, after] + ABOVE_M)
            & (z > np.maximum(z[row, before], z[row, after]) + ABOVE_M))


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


def _across(area, valid, z):
    ridge = _crest(z, valid)
    # Interpolate only a *decision to withhold*, never an elevation. Bridge
    # short gaps bounded by observed ridge points. Missing side support can
    # break a scan even when the crest itself is still fully measured.
    cut = ridge.copy()
    # Each intervening cell must be within the shore radius of at least
    # one witness. The two witnesses cannot be an unbounded distance apart.
    for width in range(1, min(2*EDGE_CELLS, len(area)-2)+1):
        ends = ridge[:-width-1] & ridge[width+1:]
        if not ends.any():
            continue
        low = np.maximum(z[:-width-1], z[width+1:]) - ABOVE_M
        for j in range(1, width+1):
            sl = slice(j, j+len(ends))
            ends &= ~valid[sl] | (z[sl] >= low)
        for j in range(1, width+1):
            cut[j:j+len(ends)] |= ends
    # A clipped grid may end before the second witness. Only extend an
    # observed run of crest (not a solitary spike), within the same radius.
    # A measured depression anywhere on that path terminates propagation.
    for peaks, ok, h, out in ((ridge, valid, z, cut),
                              (ridge[::-1], valid[::-1], z[::-1], cut[::-1])):
        active = peaks[:-1] & peaks[1:]
        for j in range(1, min(EDGE_CELLS, len(area)-2)+1):
            active = active[:-1] & (~ok[1+j:] | (h[1+j:] >= h[1:-j]-ABOVE_M))
            out[1+j:] |= active
    return area & cut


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
    # Follow each continuous run all the way to its wet endpoints. A
    # one-cell filter would leave a fictitious peak inside a wide opening.
    bank = np.full(z.shape, -np.inf)
    for path, labels, levels in ((ridge, parts, bank), (ridge.T, parts.T, bank.T)):
        for step in (1, -1):
            scan = path[:, ::step]
            index = np.maximum.accumulate(np.where(scan, 0, np.arange(scan.shape[1])), axis=1)
            ref = np.take_along_axis(labels[:, ::step], index, axis=1)
            view = levels[:, ::step]
            np.maximum(view, medians[ref], out=view)
    return ridge & (~measured | (z > bank + ABOVE_M))


def barriers(area, measured, z):
    """Restrict preliminary cuts to independently viable water components."""
    heights = np.where(measured, z, 0.).astype(np.float64)
    profile = (_exposed_profile(area, measured, heights)
               | _exposed_profile(area.T, measured.T, heights.T).T)
    ridge = (_across(area, measured, heights)
             | _across(area.T, measured.T, heights.T).T | profile)
    if not ridge.any():
        return ridge, profile
    ridge = profile | _above_water(ridge, area, measured, heights)
    # A local bump below the water tolerance is not a dam. Cut a crest first only
    # when it actually separates wet regions. Other high ground must still pass
    # the absolute height test below. Eight-neighbour dry complements four-neighbour wet.
    regions, count = nd.label(area & ~ridge, CROSS)
    crests, n = nd.label(ridge, np.ones((3, 3), bool))
    if not n or count < 2:
        return np.zeros_like(area), np.zeros_like(area)
    # Small protrusions cannot independently establish a body on either side.
    eligible = np.bincount(regions.ravel()) >= MIN_CELLS
    regions[~eligible[regions]] = 0
    lo = np.full(n+1, count+1)
    hi = np.zeros(n+1, dtype=int)
    for a, b in ((crests, regions), (crests.T, regions.T)):
        for dry, wet in ((a[:, :-1], b[:, 1:]), (a[:, 1:], b[:, :-1])):
            use = (dry != 0) & (wet != 0)
            np.minimum.at(lo, dry[use], wet[use])
            np.maximum.at(hi, dry[use], wet[use])
    cut = (lo < hi)[crests]
    return cut, profile & cut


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


def _sectors(contacts, z):
    y, x = np.where(contacts)
    if not len(x):
        return []
    theta = np.arctan2(y-y.mean(), x-x.mean())
    labels = np.floor((theta+np.pi)*SECTORS/(2*np.pi)).astype(int) % SECTORS
    return [float(np.median(z[y[labels == t], x[labels == t]])) for t in range(SECTORS)
            if (labels == t).sum() >= MIN_CONTACTS]


def initial_water(p):
    """Evaluate every surviving component after each removal, including its own level."""
    good, heights, votes = p['good'], p['z'], p['v']
    require(good.ndim == 2 and good.dtype.kind == 'b' and heights.shape == good.shape
            and heights.dtype.kind == 'f' and votes.shape == good.shape + (8,)
            and votes.dtype == np.uint16,
            'inconsistent water evidence grids')
    _, occ, seen, _, wet, bad, sam, ade = votes.astype('i').transpose(2, 0, 1)
    candidate = ((wet >= 2) & (wet*2 >= seen) & (bad < 2) & (occ <= np.maximum(seen, 2))
                 & ((sam >= 2) | (ade >= 2)))
    measured = good & np.isfinite(heights)
    blocked, profiles = barriers(candidate, measured, heights)
    code = np.zeros(wet.shape, 'u1')
    level = np.full(wet.shape, np.nan, 'f')
    body = np.zeros(wet.shape, 'i')
    records, rejected = [], []

    def reject(area, why):
        size = int(area.sum())
        if size:
            rejected.append(dict(cells=size, reason=why))

    reject(blocked & measured, 'elevated barrier')
    reject(blocked & ~measured, 'unknown crest gap')
    pending = deque(components(candidate & ~blocked))
    while pending:
        origin, local = pending.popleft()
        n = int(local.sum())
        if n < MIN_CELLS:
            reject(local, 'small component')
            continue
        box, use = _window(origin, local, wet.shape)
        z, valid = heights[box].astype(float), measured[box]
        inside = use & valid
        # Never borrow a neighbouring pool or a cut crest as independent shore.
        accessible = use | ~candidate[box]
        edge = nd.binary_dilation(use, CROSS, iterations=EDGE_CELLS, mask=accessible)
        edge &= ~use & valid
        if not inside.any():
            reject(use, 'non-finite level' if (use & good[box]).any() else 'no interior height support')
            continue
        base = np.percentile(z[edge], EDGE_PERCENTILE) if edge.any() else np.median(z[inside])
        targets = inside & (np.abs(z-base) < SUPPORT_M)
        # A dry crest may be the only exterior sample. Its height cannot
        # replace a supported interior. On a continuing slope the window is
        # asymmetric, so centre it on this pool's own observations as well.
        at_slope = (nd.binary_dilation(use, CROSS) & profiles[box]).any()
        if inside.sum() >= MIN_TARGETS and (targets.sum() < MIN_TARGETS or at_slope):
            base = np.median(z[inside])
            targets = inside & (np.abs(z-base) < SUPPORT_M)
        h = float(np.median(z[targets])) if targets.sum() >= MIN_TARGETS else float(base)
        if not (np.isfinite(h) and abs(h) <= float(np.finfo(level.dtype).max)):
            reject(use, 'non-finite level')
            continue
        remove = inside & ((z > h+ABOVE_M) | (z < h-BELOW_M))
        if remove.any():
            reject(remove, 'inconsistent level')
            blocked[box] |= remove
            # Only a split requires new levels. Repeatedly clipping one noisy
            # surface would shift the median and progressively erode the shoreline.
            use &= ~remove
            n = int(use.sum())
            if n < MIN_CELLS:
                reject(use, 'small component')
                continue
            parts, count = nd.label(use, CROSS)
            if count > 1:
                sizes = np.bincount(parts.ravel())
                small = use & (sizes[parts] < MIN_CELLS)
                reject(small, 'small component')
                use &= ~small
                n = int(use.sum())
                if not n:
                    continue
                if np.count_nonzero(sizes[1:] >= MIN_CELLS) > 1:
                    pending.extend(components(use, tuple(s.start for s in box)))
                    continue
            if not (inside & use).any():
                reject(use, 'no remaining interior height support')
                continue
            targets &= use
        # An external percentile cannot by itself establish a water
        # level against conflicting sparse observations. Keep this separate
        # from the asymmetric per-cell clipping test (e.g. a low dry bank).
        if targets.sum() < MIN_TARGETS and edge.any():
            centre = np.median(z[inside & use])
            if not targets.any() or abs(h-centre) > ABOVE_M:
                reject(use, 'shore conflicts with sparse interior')
                continue
        accessible = use | ~candidate[box]
        contacts = nd.binary_dilation(use, CROSS, iterations=CONTACT_CELLS, mask=accessible)
        contacts &= ~use & valid & (np.abs(z-h) < SHORE_CONTACT_M)
        sectors = _sectors(contacts, z)
        first, second = sam[box][use] >= 2, ade[box][use] >= 2
        stable = bool(len(sectors) >= 3 and np.ptp(sectors) <= SHORE_SPAN_M
                      and targets.sum() >= MIN_STABLE_SUPPORT
                      and first.mean() > MODEL_SHARE and second.mean() > MODEL_SHARE)
        key = len(records) + 1
        code[box][use] = 2 if stable else 4
        level[box][use] = h
        body[box][use] = key
        records.append(dict(id=key, level=h, cells=n, source='inferred' if stable else 'temporary',
                            sectors=sectors, sam2=int(first.sum()), ade2=int(second.sum()),
                            positive_views=stats(wet[box][use]), inside_support=int(targets.sum()),
                            edge_support=int(edge.sum())))
    un = (wet >= 1) & (wet*3 >= seen) & ~measured & (code == 0)
    data = dict(w=code, body=body, level=level, un=un, barrier=blocked)
    report = dict(bodies=records, rejected=rejected, cells=int((code > 0).sum()),
                  candidates=int(candidate.sum()), blocked=int(blocked.sum()))
    require(report['cells'] + sum(r['cells'] for r in rejected) == report['candidates'],
            'water candidate accounting')
    check_body_ledger(data, records, report['cells'], 'initial')
    return data, report
