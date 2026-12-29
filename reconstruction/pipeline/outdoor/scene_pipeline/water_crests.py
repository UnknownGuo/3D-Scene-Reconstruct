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
        if np.any(np.abs(z[row, lo:hi][use]-h) > ABOVE_M):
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
            if np.any(np.abs(check-h) > ABOVE_M):
                continue
        return pos, lo, hi, sides


def _follow(x, width, h, valid, z, gap, flank):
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
        gap[row, lo:hi] |= ~use
        if use.all():
            flank[row, sides] = True
            if len(sides) == 2 and valid[row, sides].all():
                break


def _strip_ends(peaks, valid, z):
    """Check clipped or partially missing ends of coherent constant-width runs."""
    gap = np.zeros_like(valid)
    flank = np.zeros_like(valid)
    if not peaks.any() or valid.all():
        return gap, flank
    labels, _ = nd.label(peaks, nd.generate_binary_structure(2, 2))
    for key, (rows, cols) in enumerate(nd.find_objects(labels), 1):
        if rows.stop-rows.start <= SPAN:
            continue
        cells = labels[rows, cols] == key
        r, c = np.nonzero(cells)
        widths = np.bincount(r)
        width = int(widths[0])
        if width > SPAN or np.any(widths != width) or np.any(c[width-1::width]-c[::width] != width-1):
            continue
        heights = z[rows, cols][cells]
        if np.ptp(heights) > ABOVE_M:
            continue
        x = c[::width]+cols.start
        h = np.median(heights)
        for step, sl in ((1, slice(rows.stop, None)), (-1, slice(rows.start))):
            _follow(x[::step], width, h, *(a[sl][::step] for a in (valid, z, gap, flank)))
    return gap, flank


def _continuous(peaks, z, bridge):
    # A chain needs an observed centre and a compatible neighbour on
    # either side. Allow a shorter arm abutting a verified interruption.
    h = np.where(peaks, z, -np.inf)
    chain = np.zeros_like(peaks)
    chain[1:-1] = (peaks[1:-1] & (np.abs(_wide(h[:-2])-z[1:-1]) <= ABOVE_M)
                   & (np.abs(_wide(h[2:])-z[1:-1]) <= ABOVE_M))
    return peaks & nd.maximum_filter(chain | bridge, 3)


def _across(area, valid, z):
    peaks = _crest(z, valid)
    blank = np.zeros_like(area)
    if len(area) < 3 or not peaks.any():
        return area & peaks, blank, blank, blank
    need = nd.maximum_filter1d(~valid, 2*SPAN+1, axis=1)
    need[:, 0] = need[:, -1] = True
    if not (need & area & ~peaks).any():
        return area & _continuous(peaks, z, blank), blank, blank, blank
    strip, flank = _strip_ends(peaks, valid, z)
    a, left, strong = _trace(peaks, valid, z)
    b, right, other = _trace(peaks[::-1], valid[::-1], z[::-1])
    ends = _to_border(b*right, valid[::-1])[::-1] | _to_border(a*left, valid)
    b, right = b[::-1], right[::-1]
    bridge = (a > 0) & (b > 0) & (a+b <= SPAN+1) & (left | right)
    bridge = (bridge | ends) & need
    sustained = (strong | other[::-1]) & ((left & right) | ends)
    return _continuous(peaks, z, bridge) | bridge, bridge & sustained, strip, flank


def _shoulder(z, valid):
    """Lowest observed shoulder on the left within one support span.

    Take the highest sample in each trailing bank window. A missing
    return invalidates the window. At the array limit only the in-bounds
    part participates. Shift once to exclude the centre itself.
    """
    high = nd.maximum_filter1d(np.where(valid, z, np.inf), EDGE_CELLS, axis=1,
                               origin=(EDGE_CELLS-1)//2, mode='nearest')
    low = nd.minimum_filter1d(high, SPAN, axis=1, origin=(SPAN-1)//2, mode='nearest')
    return np.pad(low[:, :-1], ((0, 0), (1, 0)), constant_values=np.inf)


def _relief(z, valid):
    """Sustained prominence above both shoulders, even on a varying crest.

    This supplies measured cuts only. Do not propagate this weaker
    continuity across a void or use it to infer a gap elevation.
    """
    if min(z.shape) < 3:
        return np.zeros_like(valid)
    floor = np.maximum(_shoulder(z, valid), _shoulder(z[:, ::-1], valid[:, ::-1])[:, ::-1])
    ridge = valid & (z > floor + ABOVE_M)
    near = nd.maximum_filter1d(ridge, 3, axis=1)
    chain = np.zeros_like(ridge)
    chain[1:-1] = ridge[1:-1] & near[:-2] & near[2:]
    ridge &= nd.maximum_filter(chain, 3)
    # A clipped terminal lacks one shoulder. The adjacent measured
    # profile can still constrain its minimum elevation.
    for col, inside in ((0, 1), (-1, -2)):
        limit = np.where(ridge[:, inside], floor[:, inside], np.inf)
        ridge[:, col] |= valid[:, col] & (z[:, col] > nd.minimum_filter1d(limit, 3) + ABOVE_M)
    return ridge


def crest_cuts(area, valid, z):
    """Combine both orientations before deciding on a missing flank."""
    row, long_row, straight, flank = _across(area, valid, z)
    col, long_col, other, side = _across(area.T, valid.T, z.T)
    # A full-width measured profile explains a lateral void. A verified
    # continuation of the other crest still takes precedence at a junction.
    possible = valid | ~(flank | side.T)
    gap = straight | other.T
    observed = _relief(z, valid) | _relief(z.T, valid.T).T
    cut = area & (observed | gap | ((row | col.T) & possible))
    sustained = cut & ~valid & (gap | long_row | long_col.T)
    return cut, sustained
