"""Measured cross sections and short interruptions on a half-metre vote grid.

Water uses face neighbours. Its dry complement may move one column per
row. No missing elevation is ever interpolated into the height plane.
"""

import numpy as np
from scipy import ndimage as nd

from .water_paths import ABOVE_M, EDGE_CELLS, SPAN, _sustained, missing_ridge
from .water_channels import narrow_channels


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
        # An unsupported sideways shift cannot dodge a measured low.
        if pos != nominal and not use.any():
            exact = slice(max(0, nominal), min(cols, nominal+width))
            if np.all(valid[row, exact] & (z[row, exact] < h-ABOVE_M)):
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


def _follow(x, width, h, valid, z, coverage, flank, opening):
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
            # Preserve a measured opening spanning the full section.
            # Mark its measured extent only. The other end may
            # predict a different position one step away.
            if 0 <= nominal and nominal+width <= z.shape[1]:
                strip = slice(nominal, nominal+width)
                if (valid[row, strip] & (z[row, strip] < h-ABOVE_M)).all():
                    opening[row, strip] = True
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


def _strip_ends(peaks, valid, z, witnesses=None, *, measured_cuts=None, opening=None, agreed=None):
    """Return voids and flanks. Add verified high returns to measured_cuts.

    An absolute change along a sustained strip is acceptable with
    independent shoulder evidence in at least one bank radius of rows.
    Neither the width nor a turn can be inferred from one clipped section.
    """
    coverage = np.zeros_like(valid)
    flank = np.zeros_like(valid)
    if not peaks.any() or valid.all():
        return coverage, flank
    first = np.zeros_like(valid)
    second = np.zeros_like(valid)
    for rows, x, width in _spans(peaks):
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
        for step, sl, seen in ((1, slice(rows.stop, None), first), (-1, slice(rows.start), second)):
            _follow(x[::step], width, h, *(a[sl][::step] for a in (valid, z, coverage, flank, seen)))
    # A measured pass can protect its immediate lateral alternatives.
    # Only overlapping measurements from both ends can overrule an
    # independently supported break in the adjacent column.
    if opening is not None:
        opening |= nd.maximum_filter1d(first | second, 3, axis=1)
    if agreed is not None:
        agreed |= nd.maximum_filter1d(first & second, 3, axis=1)
    if measured_cuts is not None:
        measured_cuts |= coverage & valid
    return coverage & ~valid, flank


def _interruptions(peaks, valid, z):
    """Short, not necessarily straight gaps still require height continuity."""
    blank = np.zeros_like(valid)
    if len(z) < 3 or valid.all():
        return blank, blank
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


def _opposite_sections(peaks, valid, measured):
    """One absent section between two observed profiles.

    A plateau may stay in the same column or move by one. Exclude a
    lateral void when both high observations lie on the same side of
    it, or when an adjacent measured crest already explains the step.
    """
    gap = np.zeros_like(peaks)
    if len(peaks) < 3 or valid.all() or not peaks.any():
        return gap
    before, after = peaks[:-2], peaks[2:]
    near = nd.maximum_filter1d(peaks, 3, axis=1)
    hit = before | after
    hit[:, 1:-1] |= ((before[:, 2:] & after[:, :-2])
                     | (after[:, 2:] & before[:, :-2]))
    gap[1:-1] = near[:-2] & hit & near[2:]
    return gap & ~valid & ~nd.maximum_filter1d(measured | peaks, 3, axis=1)


def _rise(z, valid):
    """Base before the first ascending step since the last descent or gap."""
    pair = valid[:, 1:] & valid[:, :-1]
    step = np.diff(z, axis=1)
    ix = np.arange(1, z.shape[1])
    rise = pair & (step > ABOVE_M)
    down = pair & (step < -ABOVE_M)

    def previous(mask):
        return np.maximum.accumulate(np.pad(np.where(mask, ix, 0), ((0, 0), (1, 0))), axis=1)

    reset = previous(down | ~pair)
    seen = previous(rise)
    first = rise & (seen[:, :-1] <= reset[:, :-1])
    base = previous(first)
    ok = base > previous(~pair)
    return np.where(ok, np.take_along_axis(z, np.maximum(0, base-1), axis=1), np.inf), seen > reset


def _terrace(z, valid):
    """Include a shoulder below an adjacent higher step of the same crest.

    Looking from each outer bank, keep the first rise until a new
    ascent after a descent. At least one inward face must still be
    ascending. This excludes a trough between two separate ridges.
    """
    left, up = _rise(z, valid)
    right, down = _rise(z[:, ::-1], valid[:, ::-1])
    return valid & (up | down[:, ::-1]) & (z > np.maximum(left, right[:, ::-1]) + ABOVE_M)


def _floor(z, valid):
    near = nd.minimum_filter(np.where(valid, z, np.inf),
                             footprint=nd.generate_binary_structure(2, 1))
    return valid & (z <= near+ABOVE_M)


def _troughs(trough, chain, area, valid, z, min_cells):
    """Support small basins by measured area as well as longitudinal span.

    Missing bank returns can interrupt the transverse trough test on
    fully measured water. Extend evidence at most one bank radius in
    that neighbourhood. Every step needs a face and compatible heights.
    """
    observed = trough.copy()
    if not valid.all() and trough.any():
        domain = valid & area & nd.binary_dilation(~valid, iterations=EDGE_CELLS)
        for _ in range(EDGE_CELLS):
            known = trough.copy()
            for dst, src, h in ((trough, known, z), (trough.T, known.T, z.T)):
                link = np.abs(np.diff(h, axis=0)) <= ABOVE_M
                dst[1:] |= src[:-1] & link
                dst[:-1] |= src[1:] & link
            trough &= domain | known
    # A local saddle may look like a transverse trough, even when
    # it drains immediately through a lower measured face.
    floor = _floor(z, valid)
    trough &= floor
    chain &= floor
    labels, _ = nd.label(trough)
    viable = trough & (np.bincount(labels.ravel())[labels] >= min_cells)
    # Even a subminimum channel must be counted as a fragment, not
    # partly as a crest, if its own measured chain is unbroken.
    continued = (trough & ~observed) & nd.binary_dilation(chain, iterations=EDGE_CELLS)
    # A saddle can be both a transverse trough and a longitudinal
    # peak. Do not classify an inlier of this trough as its own rim.
    reference = np.zeros_like(viable)
    if viable.any():
        ids = np.unique(labels[viable])
        centre = nd.median(z[viable], labels[viable], ids)
        reference[viable] = z[viable] <= centre[np.searchsorted(ids, labels[viable])] + ABOVE_M
    # Chain length alone cannot make a high notch the floor of a
    # viable lower trough. Keep chain support for small fragments.
    return viable, ((chain | continued) & ~viable) | reference, reference


def _corner_void(upright, across, z, valid):
    """A missing outside corner between a pair of measured arm tips.

    Only admit a bend if both arms span a full contact radius and
    share a measured lower shoulder. A stair in the same bank has a
    high return at that common shoulder. Never block an observed gap.
    """
    missing = np.zeros_like(valid)
    if valid.all() or min(z.shape) <= EDGE_CELLS:
        return missing
    for row in (1, -1):
        for col in (1, -1):
            h, seen, up, left, gap = (a[::row, ::col] for a in (z, valid, upright, across, missing))
            end = slice(EDGE_CELLS, None)
            tip = h[EDGE_CELLS-1:-1, end]
            lower = seen[EDGE_CELLS-1:-1, EDGE_CELLS-1:-1] & (
                h[EDGE_CELLS-1:-1, EDGE_CELLS-1:-1] < np.minimum(tip, h[end, EDGE_CELLS-1:-1])-ABOVE_M)
            for k in range(1, EDGE_CELLS+1):
                at = slice(EDGE_CELLS-k, -k)
                lower &= up[at, end] & seen[at, end] & (np.abs(h[at, end]-tip) <= ABOVE_M)
                lower &= left[end, at] & seen[end, at] & (np.abs(h[end, at]-tip) <= ABOVE_M)
            gap[end, end] |= lower
    return missing & ~valid


def _basin_floor(reference, ridge, z, valid, wet, min_cells):
    """Do not propagate a crossing through the bottom of a real channel.

    A clipped trough can be supported by the measured faces alone. Look
    for a floor spanning a complete four-face cycle, or for measured
    enclosing steps along both axes. An isolated linear furrow without
    ends may also be a ripple on the raised arm. No exterior heights are
    inferred. This can only veto a local peak or a proposed junction.
    """
    if not reference.any():
        return reference
    # Take the entire measured floor at a turn. A trough can change
    # axis in a corner where neither complete cross section exists.
    bottom = wet & ~ridge & _floor(z, valid)
    # Unsupported cells can separate two observed parts of a
    # narrow turn. Only allow the same unresolved pass as the physical
    # grid, and never treat it as an extra measured return.
    gap = wet & ~ridge & ~valid
    if gap.any():
        faces = nd.generate_binary_structure(2, 1)
        gap &= nd.convolve(bottom.astype(np.int8), faces, mode='constant') >= 2
        # A missing flank must not let an elevated saddle borrow a
        # neighbouring floor. Apply the measured step limit to all its contacts.
        lo = nd.minimum_filter(np.where(bottom, z, np.inf), footprint=faces)
        hi = nd.maximum_filter(np.where(bottom, z, -np.inf), footprint=faces)
        # Adjacent missing cells will be traversed as one gap below.
        # Decide on the full connected opening before joining either bank.
        keys, count = nd.label(gap, faces)
        bottom_at_gap = np.full(count+1, np.inf)
        top_at_gap = np.full(count+1, -np.inf)
        labels = keys[gap]
        np.minimum.at(bottom_at_gap, labels, lo[gap])
        np.maximum.at(top_at_gap, labels, hi[gap])
        gap[gap] = (top_at_gap-bottom_at_gap <= ABOVE_M)[labels]
    area, n = nd.label(bottom | gap)
    witnessed = np.bincount(area[reference], minlength=n+1) > 0
    enough = np.bincount(area[bottom], minlength=n+1) >= min_cells
    area[~bottom] = 0
    resolved = np.ones(n+1, bool)
    for labels, h, observed in ((area, z, valid), (area.T, z.T, valid.T)):
        walls = np.zeros(n+1, bool)
        for step in (1, -1):
            key, levels = labels[::step], h[::step]
            rise = observed[::step][1:] & (levels[1:] > levels[:-1]+ABOVE_M)
            walls[key[:-1][rise]] = True
        resolved &= walls
    corner = area[:-1, :-1]
    square = (corner == area[1:, :-1]) & (corner == area[:-1, 1:]) & (corner == area[1:, 1:])
    resolved[corner[square]] = True
    resolved[0] = False
    return (resolved & witnessed & enough)[area]


def _interior_tops(ridge, z, valid):
    """Is a measured enclosure a high part of the ridge or a real basin?

    Require a closed perimeter, no missing interior and no point below
    even the lowest adjacent crest by more than the upper tolerance.
    A single low witness or a connection to the exterior prevents this
    attribution. Never use this to close an unknown or a measured pass.
    """
    parts, n = nd.label(~ridge)
    outside = np.zeros(n+1, bool)
    outside[0] = True
    for ids in (parts[0], parts[-1], parts[:, 0], parts[:, -1], parts[~valid]):
        outside[ids] = True
    interior = ~outside[parts]
    if not interior.any():
        return interior
    floor = np.full(n+1, np.inf)
    for mask, height, key, cells in ((ridge, z, parts, interior),
                                     (ridge.T, z.T, parts.T, interior.T)):
        for step in (1, -1):
            faces = mask[::step][:-1] & cells[::step][1:]
            np.minimum.at(floor, key[::step][1:][faces], height[::step][:-1][faces])
    outside[parts[interior & (z < floor[parts]-ABOVE_M)]] = True
    return ~outside[parts]


def _clipped_arms(peaks, sections, strong, z, valid):
    """Support for short arms at a clipped grid edge.

    Verify either the short surface across a wide arm or a full bank
    radius of consecutive relief on a narrow one. Only the longitudinal
    length test gets a border allowance, at most one bank radius per end.
    No height is estimated outside the image.
    """
    high = nd.maximum_filter1d(np.where(valid, z, np.inf), EDGE_CELLS, axis=1)
    low = nd.minimum_filter1d(z, EDGE_CELLS, axis=1)
    band = sections & (high-low <= ABOVE_M)
    broad = nd.maximum_filter1d(band, EDGE_CELLS, axis=1)
    narrow = peaks & nd.minimum_filter1d(strong, EDGE_CELLS, axis=0)
    supported = sections & (broad | narrow)
    with_border = np.pad(supported, ((EDGE_CELLS, EDGE_CELLS), (0, 0)), mode='edge')
    return _sustained(with_border)[EDGE_CELLS:-EDGE_CELLS]


def _profiles(peaks, valid, z, measured, relief):
    """Full peak and trough profiles need no fixed transverse width."""
    arc, long_arc = _interruptions(peaks, valid, z)
    missing = _opposite_sections(peaks, valid, measured)
    # The far side of a void may already be inside a crossing. Its
    # measured top has no exposed shoulders. Check the approach from
    # either direction and require a compatible measured return.
    if not valid.all():
        for step in (1, -1):
            edge, h, known, gap = (a[::step] for a in (peaks, z, valid, missing))
            hit = edge[:-3] & edge[1:-2] & ~known[2:-1] & known[3:]
            gap[2:-1] |= hit & (np.abs(h[1:-2]-h[3:]) <= ABOVE_M)
    crest = (peaks | missing) & _sustained(peaks | arc | missing)
    # A lone step on a rough water surface is not an inclined crest.
    steps = _terrace(z, valid) & ~peaks
    crest |= _sustained(steps) | _clipped_arms(peaks, peaks | steps, relief, z, valid)
    return crest, _crest(-z, valid), arc, long_arc


def _approach(seed, z, valid):
    """Follow a measured arm up to a crossing, stopping at any low or void.

    Estimate its lower envelope over one bank radius of successive
    profiles, allowing a one-column shift. No height is propagated
    sideways beyond these observed profiles.
    """
    floor = np.where(seed & valid, z, np.inf)
    for _ in range(1, EDGE_CELLS):
        last = nd.minimum_filter1d(floor[:-1], 3, axis=1)
        floor[1:] = np.where(seed[1:] & np.isfinite(last), np.minimum(z[1:], last), np.inf)
        floor[0] = np.inf
    ix = np.arange(len(seed))[:, None]
    start = np.maximum.accumulate(np.where(np.isfinite(floor) | ~valid, ix, 0), axis=0)
    high = valid & (z >= np.take_along_axis(floor, start, axis=0)-ABOVE_M)
    stop = np.maximum.accumulate(np.where(~high, ix, 0), axis=0)
    return high & (start >= stop) & ~seed


def _across(claim, z, valid):
    """Stop on either a measured step, a cumulative change or an unobserved face."""
    ix = np.arange(z.shape[1])
    reached = np.zeros_like(valid)
    for step in (1, -1):
        seed, h, known = (a[:, ::step] for a in (claim, z, valid))
        reset = seed | ~known
        reset[:, 1:] |= np.abs(np.diff(h, axis=1)) > ABOVE_M
        last = np.maximum.accumulate(np.where(reset, ix, 0), axis=1)
        matched = np.abs(h - np.take_along_axis(h, last, axis=1)) <= ABOVE_M
        reached[:, ::step] |= known & np.take_along_axis(seed, last, axis=1) & matched
    return reached


def _junctions(sections, z, valid):
    """At an intersection neither axis has a complete drop on both sides.

    Each arm must independently reach the same measured cross section
    and match a locally coherent surface there. An oblique crossing
    need not enter and leave at the same column.
    """
    if not sections.any():
        return np.zeros_like(valid)
    high = nd.maximum_filter1d(np.where(valid, z, np.inf), EDGE_CELLS, axis=1)
    low = nd.minimum_filter1d(z, EDGE_CELLS, axis=1)
    band = valid & (high-low <= ABOVE_M)
    a = _approach(sections, z, valid)
    b = _approach(sections[::-1], z[::-1], valid[::-1])[::-1]
    return _across(a & band, z, valid) & _across(b & band, z, valid)


def _dry_continuation(dry, measured, z):
    """Keep an unvoted section for incidence only if the crest joins across a face."""
    if not dry.any():
        return dry
    touch = np.zeros_like(dry)
    for out, hit, h, land in ((touch, measured, z, dry), (touch.T, measured.T, z.T, dry.T)):
        same = np.abs(np.diff(h, axis=0)) <= ABOVE_M
        out[:-1] |= land[:-1] & hit[1:] & same
        out[1:] |= land[1:] & hit[:-1] & same
    return nd.binary_propagation(touch, mask=dry)


def _hole(measured, valid, fitted):
    """Connect two sections across one absent return on a sustained ridge.

    Prefer the same column, then a diagonal whose midpoint is unique.
    Only consider both digital phases if neither is established.
    """
    gap = np.zeros_like(valid)
    if valid.all() or len(valid) < 3 or not measured.any():
        return gap
    upper, lower = measured[:-2], measured[2:]
    mid = gap[1:-1]
    mid[:] = upper & lower
    cross = (upper[:, :-2] & lower[:, 2:]) | (lower[:, :-2] & upper[:, 2:])
    mid[:, 1:-1] |= cross & ~nd.maximum_filter1d(mid, 3, axis=1)[:, 1:-1]
    neighbours = nd.maximum_filter1d(measured, 3, axis=1)
    step = (neighbours[:-2] & lower) | (neighbours[2:] & upper)
    mid |= step & ~nd.maximum_filter1d(mid, 3, axis=1)
    gap &= ~valid & ~neighbours
    # When a gap has two possible positions, prefer the fitted end.
    # A two-column step in two rows has only one digital midpoint.
    allowed = ~nd.maximum_filter1d(fitted, 3, axis=1)
    allowed[1:-1, 1:-1] |= cross
    return gap & _sustained(gap | measured) & allowed


def _low_pass(peaks, valid, z):
    """A full measured opening across two aligned sections.

    Accept or reject the union of both runs together. Otherwise a
    partial descent could incorrectly reopen a higher adjacent step.
    The clearance protects lateral voids only from unanchored guesses.
    """
    clear = np.zeros_like(valid)
    if len(z) < 3 or valid.all():
        return clear
    before, after = peaks[:-2], peaks[2:]
    span = before | after
    below = (before & after & valid[1:-1]
             & (z[1:-1] + ABOVE_M < np.minimum(z[:-2], z[2:])))
    if below.any():
        blocked = nd.binary_propagation(span & ~below, mask=span, structure=np.ones((1, 3), bool))
        clear[1:-1] = nd.maximum_filter1d(below & ~blocked, 2*EDGE_CELLS+1, axis=1)
    return clear


def _basin_rim(complete, basin, valley, area, peaks, z, vlink, hlink):
    """Reconcile the measured rim and missing returns on a supported floor."""
    if basin.any():
        # A measured rim with a missing outer shoulder must touch a
        # supported floor and stand above every nearby measured basin.
        tall = nd.maximum_filter(np.where(basin, z, -np.inf), 2*EDGE_CELLS+1)
        complete |= area & peaks & nd.binary_dilation(basin) & (z > tall+ABOVE_M)
        # A pair of measured trough cells in the same direction
        # supports the floor through a single missing return here.
        floor = basin & valley
        for cuts, bridge, bank in ((complete, vlink, floor), (complete.T, hlink, floor.T)):
            cuts[1:-1] &= ~(bridge[1:-1] & bank[:-2] & bank[2:])
    return complete


def crest_cuts(area, valid, z, min_cells):
    """Combine both orientations before deciding on a missing flank."""
    row, strong = _relief(z, valid)
    col, other = _relief(z.T, valid.T)
    witnessed = strong | other.T
    peaks = row | col.T
    measured = witnessed.copy()
    high, ridge = _crest(z, valid), _crest(z.T, valid.T)
    opening = np.zeros_like(valid)
    # A transverse profile may be on the floor of the higher pool.
    # Require a visible drop before adding it to this direction.
    exposed = valid & ~_floor(z, valid)
    extra = peaks & exposed
    agreed = np.zeros_like(valid)
    straight, flank = _strip_ends(row | high | extra, valid, z, witnessed,
                                  measured_cuts=measured, opening=opening, agreed=agreed)
    end, side = _strip_ends(col | ridge | extra.T, valid.T, z.T, witnessed.T,
                            measured_cuts=measured.T, opening=opening.T, agreed=agreed.T)
    # Do not move an opening onto the end of an independently
    # observed straight crest, even when the next return is absent.
    for line, holes, known in ((high, opening, valid), (ridge, opening.T, valid.T)):
        if len(line) > EDGE_CELLS:
            for step in (1, -1):
                run = line[::step]
                n = len(run)-EDGE_CELLS
                aligned = np.logical_and.reduce([run[i:i+n] for i in range(EDGE_CELLS)])
                # A measured low on the far side ends this column.
                # A void or a second high cross section does not.
                aligned[:-1] &= (line | ~known)[::step][EDGE_CELLS+1:]
                holes[::step][EDGE_CELLS:] &= ~aligned
    # Do not extend a turn into the flank of a measured continuation
    # crossing its path. The whole three-section contact must be present.
    for end_mask, wall, adjacent in ((end.T, row, flank), (straight.T, col, side)):
        aligned = np.zeros_like(wall)
        aligned[1:-1] = wall[:-2] & wall[1:-1] & wall[2:]
        if len(wall) >= EDGE_CELLS:
            # A crest reaching the boundary lacks an outer witness.
            # Use the next inward step, allowing one lateral move.
            for i, j, k in ((0, 1, 2), (-1, -2, -3)):
                aligned[i] = wall[i] & wall[j] & nd.maximum_filter1d(wall[k], 3)
        end_mask &= ~(adjacent & nd.maximum_filter1d(aligned, 3, axis=1))
    gap = straight | end.T
    top, low, arc, long_arc = _profiles(high, valid, z, measured, strong)
    peak, dip, turn, long_turn = _profiles(ridge, valid.T, z.T, measured.T, other)
    vlink = _hole(strong, valid, gap)
    hlink = _hole(other, valid.T, gap.T)
    opening |= _low_pass(strong, valid, z) | _low_pass(other, valid.T, z.T).T
    opening &= ~(gap | vlink | hlink.T)
    opening |= agreed
    top |= vlink & ~opening
    peak |= hlink & ~opening.T
    gap &= ~opening
    possible = ~(flank | side.T | opening)
    local = measured | gap | ((arc | turn.T) & possible)
    # A higher bank on both sides stands between this trough and
    # any lower ground further away. Do not cross it for a shoulder.
    chain = _sustained(low) | _sustained(dip).T
    viable, valley, reference = _troughs(area & (low | dip.T), chain, area, valid, z, min_cells)
    rim = nd.binary_dilation(viable) & ~reference & (high | ridge.T)
    corner = _corner_void(top | (rim & high), peak.T | (rim & ridge.T), z, valid)
    complete = (top | peak.T | rim | corner) & (valid | ~opening)
    # Include supported steps at a crossing. Protect measured local
    # basins before considering the shared top between two raised arms.
    joint = _junctions(top & valid, z, valid) | _junctions(peak & valid.T, z.T, valid.T).T
    basin = _basin_floor(low | dip.T, complete | (local & ~valid), z, valid, area, min_cells)
    complete = _basin_rim(complete, basin, valley, area, peaks, z, vlink, hlink)
    surface = complete | (((local & ~valley) | joint) & ~basin)
    spine = (missing_ridge(high, row, valid, surface, z)
             | missing_ridge(ridge, col, valid.T, surface.T, z.T).T)
    gap |= spine
    surface |= spine
    surface = narrow_channels(surface, area, valid, z, (low, dip.T), basin,
                              exposed, long_arc, long_turn, min_cells)
    cut = area & (surface | _interior_tops(surface & valid, z, valid))
    sustained = cut & ~valid & (gap | long_arc | long_turn.T | corner)
    # Only measured, complete sections may connect two parts of
    # the same crest via dry ground. Never count dry cells as rejects.
    return cut, sustained, _dry_continuation(complete & valid & ~area, cut & valid, z)
