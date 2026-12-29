"""Measured cross sections and short interruptions on a half-metre vote grid.

Water uses face neighbours. Its dry complement may move one column per
row. No missing elevation is ever interpolated into the height plane.
"""

import numpy as np
from scipy import ndimage as nd

# Original upper excursion in metres and shore radius in half-metre cells.
ABOVE_M = .47
EDGE_CELLS = 3
# A two-sided interruption can use one shore radius from each end.
SPAN = 2*EDGE_CELLS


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


def _wide(height):
    return nd.maximum_filter1d(height, 3, axis=1, mode='constant', cval=-np.inf)


def _translations(measured, h):
    """Permitted lateral shifts between partially observed profiles."""
    if measured.all():
        return []
    choices = []
    for dx in (-1, 0, 1):
        dest = slice(max(0, dx), h.shape[1]+min(0, dx))
        src = slice(max(0, -dx), h.shape[1]-max(0, dx))
        agree = (~measured[1:, dest] | ~measured[:-1, src]
                 | (np.abs(h[:-1, src]-h[1:, dest]) <= ABOVE_M))
        # Check up to the supported gap span on either side. A lone
        # missing return should not widen an observed moving crest.
        choices.append((dest, src, nd.minimum_filter1d(agree, 2*SPAN+1, axis=1)))
    return choices


def _trace(peaks, measured, h):
    """Distances to observed sections and support for continuing a ridge."""
    active = np.where(peaks, h, -np.inf)

    def previous(field):
        prior = np.full_like(field, -np.inf)
        prior[1:] = _wide(field[:-1])
        return prior

    # A second compatible section establishes direction. For a withheld
    # passage with a separate bypass, require a full radius of support.
    pair = np.where(np.abs(previous(active)-h) <= ABOVE_M, active, -np.inf)
    sustained = pair
    for _ in range(1, EDGE_CELLS):
        sustained = np.where(np.abs(previous(sustained)-h) <= ABOVE_M, active, -np.inf)
    translations = _translations(measured, h)
    high = _wide(np.where(measured, h, -np.inf))
    distance = np.zeros_like(peaks, dtype=np.uint8)
    backed = np.zeros_like(peaks)
    strong = np.zeros_like(peaks)
    for step in range(1, min(SPAN, len(h)-1)+1):
        peak = _wide(active[:-1])
        # Prefer an observed continuation to expanding into an adjacent
        # void. Allow a partial gap if the translated profile agrees.
        possible = high[step:] < peak-ABOVE_M
        for dest, src, match in translations:
            possible[:, dest] |= np.isfinite(active[:-1, src]) & match[step-1:]
        allow = np.where(measured[step:], np.abs(h[step:]-peak) <= ABOVE_M, possible)
        active = np.where(allow, peak, -np.inf)
        pair = np.where(allow & (_wide(pair[:-1]) == peak), peak, -np.inf)
        sustained = np.where(allow & (_wide(sustained[:-1]) == peak), peak, -np.inf)
        distance[step:][np.isfinite(active) & (distance[step:] == 0)] = step
        backed[step:] |= np.isfinite(pair)
        strong[step:] |= np.isfinite(sustained)
    return distance, backed, strong


def _to_border(distance, valid):
    """Backtrace to any clipped end. A lateral exit needs an observed terminal."""
    path = (distance > 0) & (distance <= EDGE_CELLS)
    reached = np.zeros_like(path)
    reached[-1] = path[-1]
    reached[:, 0] |= path[:, 0] & valid[:, 0]
    reached[:, -1] |= path[:, -1] & valid[:, -1]
    for _ in range(1, EDGE_CELLS):
        reached[:-1] |= path[:-1] & nd.maximum_filter1d(reached[1:], 3, axis=1)
    return reached


def _straight_end(x):
    """Narrowest digital line containing the measured left edges.

    Minimise the range of intercepts over slopes between sample pairs.
    Integer numerators avoid deciding a one-cell fit by round-off. Bound
    pair enumeration to two spans plus the end; never build a scene graph.
    """
    x = x[-(2*SPAN+1):]
    i, j = np.triu_indices(len(x), 1)
    rise, run = x[j]-x[i], j-i
    b = x*run[:, None] - rise[:, None]*np.arange(len(x))
    width = np.ptp(b, axis=1)
    k = np.argmin(width/run)
    if width[k] >= run[k] or abs(rise[k]) > run[k]:
        return None
    # Centre the strip between its limiting observed cells.
    return int(rise[k]), int(run[k]), int(b[k].min()+b[k].max()+2*rise[k]*len(x))


def _location(z, valid, row, h, nominal, previous, width, direction):
    """Check the two possible unit steps, preferring the fitted digital phase."""
    cols = z.shape[1]
    if nominal >= cols or nominal+width <= 0:
        return
    for pos in sorted({previous, previous+direction}, key=lambda x: abs(x-nominal)):
        lo, hi = max(0, pos), min(cols, pos+width)
        if abs(pos-nominal) > 1 or lo >= hi:
            continue
        use = valid[row, lo:hi]
        if np.any(z[row, lo:hi][use] < h-ABOVE_M):
            continue
        sides = [c for c in (lo-1, hi) if 0 <= c < cols]
        if any(valid[row, c] and z[row, c] >= h-ABOVE_M for c in sides):
            continue
        # At a clipped side, a missing shoulder could also be a wider
        # crest. Reject a width that forces the next row over a measured
        # low for every possible unit shift.
        if len(sides) == 1 and not use.all() and row+1 < len(z):
            core = slice(max(0, pos+1), min(cols, pos+width-1))
            check = z[row+1, core][valid[row+1, core]]
            if np.any(check < h-ABOVE_M):
                continue
        return pos, lo, hi, sides


def _follow(x, width, h, valid, z, coverage, flank):
    line = _straight_end(x)
    if line is None:
        return
    rise, run, centre = line
    missing = 0
    previous = int(x[-1])
    direction = int(np.sign(rise))
    for row in range(len(z)):
        nominal = (centre + 2*row*rise + run) // (2*run)
        loc = _location(z, valid, row, h, nominal, previous, width, direction)
        if loc is None:
            break
        previous, lo, hi, sides = loc
        use = valid[row, lo:hi]
        missing = 0 if use.any() else missing+1
        if missing > EDGE_CELLS:
            break
        coverage[row, lo:hi] = True
        flank[row, max(0, lo-SPAN):lo] = True
        flank[row, hi:hi+SPAN] = True
        if use.all():
            # Allow the complete, short remainder at the edge to be
            # checked even if it cannot itself seed another strip.
            if len(sides) == 2 and valid[row, sides].all() and len(z)-row > SPAN:
                break


def _spans(peaks):
    """Equal-width runs linked by their left edge, one step per row.

    A clipped section is a possible continuation but cannot determine
    the width. Label one width at a time using only image-sized arrays.
    """
    steps = np.diff(peaks.astype(np.int8), axis=1, prepend=0, append=0)
    r, c = np.nonzero(steps == 1)
    lengths = np.nonzero(steps == -1)[1] - c
    whole = (c > 0) & (c+lengths < peaks.shape[1]) & (lengths <= SPAN)
    starts = np.zeros(peaks.shape, np.uint8)
    starts[r[whole], c[whole]] = lengths[whole]
    for width in np.unique(lengths[whole]).tolist():
        labels, _ = nd.label(starts == width, nd.generate_binary_structure(2, 2))
        for key, (rows, cols) in enumerate(nd.find_objects(labels), 1):
            if rows.stop-rows.start <= SPAN:
                continue
            y, x = np.nonzero(labels[rows, cols] == key)
            # Reject a fork. There must be exactly one interval per row.
            if len(y) == rows.stop-rows.start:
                yield rows, x+cols.start, width


def _strip_ends(peaks, valid, z, witnesses=None, *, measured_cuts=None):
    """Return voids and flanks. Add verified high returns to measured_cuts.

    An absolute change along a sustained strip is acceptable with
    independent shoulder evidence in at least one bank radius of rows.
    Neither the width nor a turn can be inferred from one clipped section.
    """
    coverage = np.zeros_like(valid)
    flank = np.zeros_like(valid)
    if not peaks.any() or valid.all():
        return coverage, flank
    for rows, x, width in _spans(peaks):
        if _straight_end(x) is None:
            continue
        points = np.arange(rows.start, rows.stop)[:, None], x[:, None]+np.arange(width)
        heights = z[points]
        if np.ptp(heights) > ABOVE_M:
            if witnesses is None or witnesses[points].any(axis=1).sum() < EDGE_CELLS:
                continue
        h = np.min(heights)
        coverage[points] = True
        # Do not widen a measured strip into an adjacent missing shoulder.
        for row, col in enumerate(x, rows.start):
            flank[row, max(0, col-SPAN):col] = True
            flank[row, col+width:col+width+SPAN] = True
        for step, sl in ((1, slice(rows.stop, None)), (-1, slice(rows.start))):
            _follow(x[::step], width, h, *(a[sl][::step] for a in (valid, z, coverage, flank)))
    if measured_cuts is not None:
        measured_cuts |= coverage & valid
    return coverage & ~valid, flank


def _interruptions(valid, z):
    """Short, not necessarily straight gaps still require height continuity."""
    blank = np.zeros_like(valid)
    if len(z) < 3 or valid.all():
        return blank, blank
    peaks = _crest(z, valid)
    if not peaks.any():
        return blank, blank
    a, left, strong = _trace(peaks, valid, z)
    b, right, other = _trace(peaks[::-1], valid[::-1], z[::-1])
    ends = _to_border(b*right, valid[::-1])[::-1] | _to_border(a*left, valid)
    b, right = b[::-1], right[::-1]
    bridge = (a > 0) & (b > 0) & (a+b <= SPAN+1) & (left | right)
    bridge = (bridge | ends) & ~valid
    sustained = (strong | other[::-1]) & ((left & right) | ends)
    return bridge, bridge & sustained


def _shoulder(z, valid):
    """Lowest observed shoulder within one support span on the left.

    Take the highest observation in each trailing bank window. A window
    with no measurement cannot be a lower shoulder. Shift once to
    exclude the centre. No missing observation contributes a height.
    """
    high = nd.maximum_filter1d(np.where(valid, z, -np.inf), EDGE_CELLS, axis=1,
                               origin=(EDGE_CELLS-1)//2, mode='nearest')
    high[~np.isfinite(high)] = np.inf
    low = nd.minimum_filter1d(high, SPAN, axis=1, origin=(SPAN-1)//2, mode='nearest')
    return np.pad(low[:, :-1], ((0, 0), (1, 0)), constant_values=np.inf)


def _relief(z, valid):
    """Measure prominence across the ridge independently of its longitudinal grade."""
    if min(z.shape) < 3:
        return np.zeros_like(valid), np.zeros_like(valid)
    floor = np.maximum(_shoulder(z, valid), _shoulder(z[:, ::-1], valid[:, ::-1])[:, ::-1])
    peaks = valid & (z > floor + ABOVE_M)
    near = nd.maximum_filter1d(peaks, 3, axis=1)
    chain = np.zeros_like(peaks)
    chain[1:-1] = peaks[1:-1] & near[:-2] & near[2:]
    strong = peaks & nd.maximum_filter(chain, 3)

    def supported(mask):
        # Check a clipped or uneven shoulder against the nearest complete
        # profile. This one-step test cannot propagate over a missing value.
        limit = nd.minimum_filter(np.where(mask, floor, np.inf), 3)
        return valid & (z > limit + ABOVE_M)

    return supported(peaks), supported(strong)


def crest_cuts(area, valid, z):
    """Combine both orientations before deciding on a missing flank."""
    row, strong = _relief(z, valid)
    col, other = _relief(z.T, valid.T)
    witnessed = strong | other.T
    if valid.all():
        return area & witnessed, np.zeros_like(area)
    peaks = row | col.T
    measured = witnessed.copy()
    straight, flank = _strip_ends(peaks, valid, z, witnessed, measured_cuts=measured)
    end, side = _strip_ends(peaks.T, valid.T, z.T, witnessed.T, measured_cuts=measured.T)
    gap = straight | end.T
    arc, long_arc = _interruptions(valid, z)
    turn, long_turn = _interruptions(valid.T, z.T)
    possible = ~(flank | side.T)
    cut = area & (measured | gap | ((arc | turn.T) & possible))
    sustained = cut & ~valid & (gap | long_arc | long_turn.T)
    return cut, sustained
