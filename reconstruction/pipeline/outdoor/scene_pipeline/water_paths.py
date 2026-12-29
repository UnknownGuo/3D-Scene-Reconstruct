"""Complete short, hidden sections of a sampled ridge without filling low openings.

A face-connected water path can be cut by an eight-connected ridge.
In each scan direction use the first column and width of a cross section
as the state. Oblique steps may shift a complete section while the
sampled ridge remains connected. Only missing samples are marked.
No elevation is substituted.
"""

import numpy as np
from scipy import ndimage as nd

# Original upper excursion in metres and shore radius in half-metre cells.
ABOVE_M = .47
EDGE_CELLS = 3
# A two-sided interruption can use one shore radius from each end.
SPAN = 2*EDGE_CELLS


def _sustained(mask, width=1, required=SPAN+1):
    """Require a continuous run through this cell, not a nearby peak.

    Count forwards and backwards for at most a support span. For a
    shorter scan the chain must span the entire array in this direction.
    """
    if not mask.any():
        return mask

    def depth(a):
        length = a.astype(np.uint8)
        for _ in range(min(len(a)-1, SPAN)):
            length[1:] = a[1:] * (1 + nd.maximum_filter1d(length[:-1], 2*width+1, axis=1))
        return length

    return mask & (depth(mask)+depth(mask[::-1])[::-1] > min(len(mask), required))


# There are at most SPAN hidden rows and SPAN+1 transverse steps.
# Prefer reusing existing cuts to any saving in lateral movement.
_CELL_COST = SPAN+2
_UNREACHED = SPAN**3*_CELL_COST + (SPAN+1)*SPAN + 1


_LINE = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], bool)


def _advance(front, nodes):
    """From the preceding row touch any cell, then traverse that whole run."""
    follow = np.zeros_like(nodes)
    touched = nodes[1:] & nd.maximum_filter1d(front[:-1], 3, axis=1)
    if touched.any():
        follow[1:] = nd.binary_propagation(touched, _LINE, mask=nodes[1:])
    return follow


def _measured_arms(peaks, required):
    """Count consecutive measured rows on a common ridge of any width."""
    length = min(len(peaks), required)

    def depth(rows):
        total = rows.astype(np.uint8)
        front = rows
        for _ in range(length-1):
            front = _advance(front, rows)
            if not front.any():
                break
            total += front
        return total

    return peaks & (depth(peaks)+depth(peaks[::-1])[::-1] > length)


def _distance(sections, arms):
    """Consecutive absent cross sections since the nearest measured arm."""
    dist = np.zeros_like(arms, np.uint8)
    front = arms
    for k in range(1, SPAN+1):
        front = _advance(front, sections) & (dist == 0)
        if not front.any():
            break
        dist[front] = k
    return dist


def _spanning(sections, arms):
    """Visible returns on both sides along one directed sequence."""
    a = _distance(sections, arms)
    b = _distance(sections[::-1], arms[::-1])[::-1]
    return (a > 0) & (b > 0) & (a+b <= SPAN+1)


def _ambiguous_flanks(arms, void):
    """Protect low passages bracketed by interruptions.

    If only a single return separates two voids, neither has two
    visible flanks. For longer runs look at the actual overlap of
    the two measured sections above and below, not their bounding box.
    """

    broken = np.zeros_like(void)
    for v, out in ((void, broken), (void[:, ::-1], broken[:, ::-1])):
        out[:, 2:] |= v[:, :-2] & ~v[:, 1:-1] & v[:, 2:]
    section = np.zeros_like(arms)
    section[1:-1] = arms[:-2] & arms[2:]
    island = nd.binary_fill_holes(void, _LINE) & ~void
    if (section & island).any():
        hit = nd.binary_propagation(void & nd.maximum_filter1d(section, 3, axis=1), _LINE, mask=void)
        touching = nd.binary_propagation(island & section, _LINE, mask=island)
        flank = touching & nd.maximum_filter1d(void & ~hit, 3, axis=1)
        # Two unrelated pairs of arms can support separate cuts.
        # A fully covered run, or a flank without its own support,
        # can instead be a real opening across the same ridge.
        partial = nd.binary_propagation(touching & ~section, _LINE, mask=touching)
        alone = nd.binary_propagation(flank, _LINE, mask=touching)
        broken |= nd.maximum_filter1d((touching & ~partial) | alone, 3, axis=1)
    return broken


def _uncertain(arms, clear, valid, current, uniform):
    """Hold a short interruption joining arms of possibly different widths."""
    void = ~valid
    broken = _ambiguous_flanks(arms, void)
    # Each end must be within one span of its measured flank.
    broad = nd.minimum_filter1d(void, 2*SPAN+1, axis=1, mode='constant')
    unsafe = nd.binary_propagation(void & (broad | broken | ~clear), _LINE, mask=void)
    gap = void & ~unsafe
    if not gap.any():
        return gap
    span = _spanning(gap, arms)
    if not span.any():
        return span
    # Prefer a narrower continuous path if it already connects two
    # arms with locally sustained width. Do not widen such a cut.
    roots = nd.binary_propagation(uniform & arms, _LINE, mask=arms)
    before = _spanning(span & current, roots)
    return span & ~nd.binary_propagation(before, _LINE, mask=span)


def _starts(mask):
    """Width at the left endpoint of each eligible, contiguous section."""
    change = np.diff(mask.astype(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
    rows, cols = np.nonzero(change == 1)
    widths = np.nonzero(change == -1)[1] - cols
    active = widths <= SPAN
    result = np.zeros_like(mask, dtype=np.uint8)
    result[rows[active], cols[active]] = widths[active]
    return result


def _reach(start, void, price, width=1):
    """Use the nearest observed row, then the least-cost path from it.

    Each step advances one row. Once reached, a section must not be
    reassigned to a farther end by another column of the same scan.
    """
    distance = np.zeros_like(start, dtype=np.uint8)
    cost = np.full(start.shape, _UNREACHED, dtype=np.int16)
    front = np.where(start, 0, _UNREACHED).astype(np.int16)
    for step in range(1, min(SPAN, len(start)-1)+1):
        prev = front[:-1]
        best = np.minimum(prev, nd.minimum_filter1d(prev, 3, axis=1)+1)
        for offset in range(2, width+1):
            best = np.minimum(best, nd.minimum_filter1d(prev, 2*offset+1, axis=1)+offset)
        active = void[step:] & (best < _UNREACHED) & (distance[step:] == 0)
        if not active.any():
            break
        front = np.where(active, best+price[step:], _UNREACHED)
        distance[step:][active] = step
        cost[step:][active] = front[active]
    return distance, cost


def _ahead(track, width):
    """Sections strictly to the right within one possible step."""
    result = np.zeros_like(track)
    for offset in range(1, width+1):
        result[:, :-offset] |= track[:, offset:]
    return result


def _isolated(section, width=1):
    """Require real, aligned, crossing or continuing sections on both sides.

    Two peaks displaced to the same side cannot establish a turn without
    a measured continuation farther out on each arm.
    """
    near = nd.maximum_filter1d(section, 2*width+1, axis=1)
    both = np.zeros_like(section)
    both[1:-1] = near[:-2] & near[2:]
    middle = np.zeros_like(section)
    middle[1:-1] = section[:-2] | section[2:]
    right = _ahead(section, width)
    left = _ahead(section[:, ::-1], width)[:, ::-1]
    middle[1:-1] |= (left[:-2] & right[2:]) | (right[:-2] & left[2:])
    for step in (1, -1):
        track = section[:, ::step]
        further = right if step == 1 else left[:, ::-1]
        upper = _ahead(track[1:-3] & further[:-4], width)
        lower = _ahead(track[3:-1] & further[4:], width)
        middle[2:-2, ::step] |= upper & lower
    return both & middle


def _anchored(anchor, exact, width):
    """Carry support from a sustained measured arm along the section path."""
    result = np.zeros_like(anchor)
    if not anchor.any():
        return result
    for step in (1, -1):
        front = anchor[::step]
        for i in range(1, min(SPAN+1, len(front))):
            front = exact[::step][i:] & nd.maximum_filter1d(front[:-1], 2*width+1, axis=1)
            if not front.any():
                break
            result[::step][i:] |= front
    return result


def _flanks(void, valid, width):
    """For one absent row require observed shoulders and their neighbours."""
    seen = void.copy()
    for offset in (1, 2):
        seen[:, offset:] &= valid[:, :-offset]
        edge = offset + width-1
        seen[:, :-edge] &= valid[:, edge:]
    return seen


def _links(section, start, void, seen, price, width=1):
    forward, first = _reach(start, void, price, width)
    back, last = (x[::-1] for x in _reach(start[::-1], void[::-1], price[::-1], width))
    stable = _sustained(start | void, width)
    span = forward + back
    links = (forward > 0) & (back > 0) & (span <= SPAN+1) & stable
    links &= (span > 2) | (seen & _isolated(section, width))
    # A final missing row can only continue a sustained crest one step.
    for end, distance in ((0, back), (-1, forward)):
        links[end] |= seen[end] & stable[end] & (distance[end] == 1)
    # Each pass charged this cross section. Remove the duplicate cost.
    # Keep equal minima conservative, without a left/right scan bias.
    total = np.where(links, first+last-price, np.iinfo(np.int16).max)
    if not links.any():
        return links
    # Two nearby embankments must not compete across a measured channel.
    # Restrict the horizontal comparison to the same run of empty sections.
    best = total
    for _ in range(SPAN):
        step = np.where(void, nd.minimum_filter1d(best, 3, axis=1), np.iinfo(np.int16).max)
        if np.array_equal(step, best):
            break
        best = step
    return links & (total == best)


def _above_opening(observed, seen, floor):
    """The low pass itself stays open even when a neighbouring tip is unseen.

    Require observed ridge sections one and two steps away on opposite
    sides, and a full low cross section between them. Only the missing
    section is put on hold. Its actual elevation remains unknown.
    """
    near = nd.maximum_filter1d(observed, 3, axis=1)
    far = nd.maximum_filter1d(observed, 5, axis=1)
    tip = np.zeros_like(seen)
    for step in (-1, 1):
        tip[::step][1:-2] |= near[::step][:-3] & far[::step][3:] & floor[::step][2:-1]
    return tip & seen


def _clear_flanks(peaks, known, z):
    """Reject proposals that would shift a ridge onto a measured flank."""
    # Never shift a missing path onto the flank of a measured continuation.
    # Broad relief can include a higher pool between two separate dams.
    # Keep only shoulders reaching a nearby two-sided crest's height.
    local = nd.minimum_filter(np.where(peaks, z, np.inf), (2*SPAN+1, 2*EDGE_CELLS+1))
    shoulder = known & ((z+ABOVE_M >= local) | ~np.isfinite(local))
    return ~nd.maximum_filter1d(peaks | shoulder, 5, axis=1)


def missing_ridge(peaks, known, valid, current, z):
    """Return short crest interruptions, including piecewise-linear turns."""
    cut = np.zeros_like(valid)
    if valid.all() or not peaks.any() or min(valid.shape) < 2:
        return cut
    # A group of voids can connect isolated noise peaks. Demand a
    # measured chain spanning the two shore radii with a shared centre,
    # within longitudinal and transverse reach of the proposed gap.
    evidence = _measured_arms(peaks, required=2*EDGE_CELLS-1)
    if not evidence.any():
        return cut
    nearby = nd.maximum_filter(evidence, (2*SPAN+1, 2*EDGE_CELLS+1))
    # Support must also be reachable along this ridge. Separate
    # ridges across observed low cells cannot supply an end each.
    nearby &= nd.binary_dilation(evidence, np.ones((3, 3), bool), iterations=SPAN, mask=peaks | ~valid)
    held = _starts(peaks | known)
    # A sampled ridge on the last column has only one visible drop.
    # Such tips still need the same longitudinal path as inner sections.
    tips = peaks.copy()
    for edge, adjacent in ((0, 1), (-1, -2)):
        tips[:, edge] |= (valid[:, edge] & valid[:, adjacent]
                          & (z[:, edge] > z[:, adjacent]+ABOVE_M))
    widths = _starts(tips)
    clear = _clear_flanks(peaks, known, z)
    missing = ~valid
    absent_width = _starts(missing)
    uniform = np.zeros_like(valid)
    fresh = (~current).astype(np.int16)
    # Two returns on each side and the intervening cross section must
    # agree. Include the actual width of the interruption in this test.
    lower = nd.minimum_filter1d(np.where(valid, z, -np.inf), 5, axis=1)
    upper = nd.maximum_filter1d(np.where(valid, z, np.inf), 5, axis=1)
    flat = upper <= lower+ABOVE_M
    for width in range(1, min(SPAN, valid.shape[1])+1):
        if width > 1:
            missing[:, :-1] &= missing[:, 1:]
            missing[:, -1] = False
            flat[:, :-1] &= flat[:, 1:]
            flat[:, -1] = False
            fresh[:, 1-width:] = 0
            fresh[:, :1-width] += ~current[:, width-1:]
        if not missing.any():
            break
        observed = widths == width
        if not observed.any():
            continue
        start = observed | ((held == width) & nd.maximum_filter(observed, 3))
        void = missing & clear
        if width > 1:
            void[:, :1-width] &= clear[:, width-1:]
        if not void.any():
            continue
        uniform |= _sustained(observed, width, EDGE_CELLS)
        seen = _flanks(void, valid, width)
        path = _links(observed, start, void, seen, fresh*_CELL_COST)
        exact = (absent_width == width) & void
        if width > 1:
            # A steep bend may move more than one column. Accept it only
            # if the entire absent section has exactly the observed width.
            # Two such runs can shift by their width and still touch at
            # the corner. A larger shift would create a through path.
            if (exact & ~path).any():
                path |= _links(observed, start, exact, seen & exact, fresh*_CELL_COST*width, width)
        path |= _above_opening(observed, seen, flat)
        # Support of an interval must be invariant to which end is
        # called its start. For larger shifts carry evidence along
        # the actual path instead of increasing the search radius.
        supported = nearby
        if width > 1:
            supported = nearby.copy()
            supported[:, :1-width] &= nearby[:, width-1:]
        if ((seen & exact & ~path) | (path & exact & ~supported)).any():
            anchor = observed & evidence
            # A sharp turn can put both ends on one side. In that
            # case require two individually sustained measured arms
            # and a complete missing section with visible flanks.
            near = nd.maximum_filter1d(anchor, 2*width+1, axis=1)
            path[1:-1] |= near[:-2] & near[2:] & exact[1:-1] & seen[1:-1]
            if width > 1:
                supported |= _anchored(anchor, exact, width)
        path &= supported
        cut |= path
        for j in range(1, width):
            cut[:, j:] |= path[:, :-j]
    return cut | _uncertain(evidence, clear, valid, current | cut, uniform)
