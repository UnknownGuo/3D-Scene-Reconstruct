"""Resolve interrupted walls and floors near narrow elevated channels.

A local height maximum on one axis may be the bottom of a channel on
the other. Compare floors only across short, compatible gaps. A wall
requires measured relief. A void is never a measurement.
"""

import numpy as np
from scipy import ndimage as nd

from .water_paths import ABOVE_M, EDGE_CELLS, SPAN, _sustained

_FACES = nd.generate_binary_structure(2, 1)


def _at_opening(keys, count, cells, near, values):
    """Range over every measured face of a connected opening."""
    low = nd.minimum_filter(np.where(near, values, np.inf), footprint=_FACES)
    high = nd.maximum_filter(np.where(near, values, -np.inf), footprint=_FACES)
    left = np.full(count+1, np.inf)
    right = np.full(count+1, -np.inf)
    np.minimum.at(left, keys[cells], low[cells])
    np.maximum.at(right, keys[cells], high[cells])
    return left, right


def _between_banks(z, valid):
    """Two higher measurements within the bank radius in the same section."""
    heights = np.where(valid, z, -np.inf)
    opposite = np.zeros_like(valid)
    for profile, paired in ((heights, opposite), (heights.T, opposite.T)):
        width = EDGE_CELLS+1
        left = nd.maximum_filter1d(profile, width, axis=1, mode='nearest', origin=(width-1)//2)
        right = nd.maximum_filter1d(profile, width, axis=1, mode='nearest', origin=-(width//2))
        paired |= profile+ABOVE_M < np.minimum(left, right)
    return valid & opposite


def _offset(row, col, dr, dc, shape):
    y, x = row+dr, col+dc
    keep = (y >= 0) & (y < shape[0]) & (x >= 0) & (x < shape[1])
    return y[keep], x[keep], keep


def _first_floor(row, col, dr, dc, coast, z, valid):
    """First supported floor beyond a measured wall. Never jump a void."""
    result = np.zeros(row.size, coast.dtype)
    active = np.arange(row.size)
    for step in range(1, SPAN+1):
        if not len(active):
            break
        y, x, keep = _offset(row[active], col[active], step*dr, step*dc, z.shape)
        ids = active[keep]
        basin = coast[y, x]
        descends = (basin > 0) & (z[row[ids], col[ids]] > z[y, x]+ABOVE_M)
        result[ids[descends]] = basin[descends]
        active = ids[(basin == 0) & valid[y, x]]
    return result


def _wall_between(apart, keys, coast, z, valid):
    """Match each wall cross section to the floor contacts of its gap.

    A junction can have more than two floors. Compare unordered incidence
    pairs, never the numerical order of component identifiers.
    """
    row, col = np.nonzero(apart)
    hit = np.zeros(int(keys.max())+1, bool)
    stride = int(coast.max())+1
    contacts, walls = [], []
    for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0),
                   (1, 1), (-1, 1), (1, -1), (-1, -1)):
        y, x, keep = _offset(row, col, dr, dc, z.shape)
        owner = keys[row[keep], col[keep]].astype(np.int64)
        basin = coast[y, x]
        if not (dr and dc):
            face = basin > 0
            contacts.append(owner[face]*stride+basin[face])
        candidate = valid[y, x] & (basin == 0)
        walls.append((y[candidate], x[candidate], owner[candidate]))
    codes = np.unique(np.concatenate(contacts))
    y, x, owner = (np.concatenate(a) for a in zip(*walls))
    for dr, dc in ((1, 0), (0, 1)):
        a = _first_floor(y, x, dr, dc, coast, z, valid)
        b = _first_floor(y, x, -dr, -dc, coast, z, valid)
        match = (a > 0) & (b > 0) & (a != b)
        for basin in (a, b):
            match &= np.isin(owner*stride+basin, codes, kind='sort')
        hit[owner[match]] = True
    return hit[keys]


def _throat(channel, coast, valid, z):
    """In a one-cell throat there is no room for a transverse sample."""
    out = np.zeros_like(channel)
    sides = np.where(valid & (coast == 0), z, -np.inf)
    for dest, bank, height in ((out, sides, z), (out.T, sides.T, z.T)):
        dest[1:-1] |= np.minimum(bank[:-2], bank[2:]) > height[1:-1]+ABOVE_M
    return channel & out


def _separates(area, valid, z, strong, keys, count, short, min_cells):
    """Retain a short cut when a measured dam separates viable floors."""
    low = nd.minimum_filter(np.where(valid, z, np.inf), footprint=_FACES)
    ground = valid & area & (z <= low+ABOVE_M)
    comps, total = nd.label(ground)
    viable = np.bincount(comps.ravel(), minlength=total+1) >= min_cells
    coast = np.where(ground & viable[comps], comps, 0)
    first, last = _at_opening(keys, count, keys > 0, coast > 0, comps)
    # A notch on a single meandering crest also has a two-sided drop.
    # Require confinement over a full transverse span before inferring
    # a channel with a second, intersecting dam.
    region = np.bincount(comps[strong], minlength=total+1) >= EDGE_CELLS
    channel = ground & (viable & region)[comps]
    channel &= nd.maximum_filter(strong, 2*SPAN+1)
    apart = (short & (first < last))[keys] & nd.maximum_filter(channel, 3)
    if not apart.any():
        return apart
    verified = _wall_between(apart, keys, coast, z, valid)
    tied = nd.maximum_filter(_throat(channel, coast, valid, z), footprint=_FACES)
    adjacent = np.bincount(keys[tied & apart], minlength=count+1)
    return apart & (verified | (adjacent > 0)[keys])


def _channel(area, valid, z, trough, min_cells):
    """Require measured floor area, confinement and relief above the exterior."""
    cells = area & ~valid
    column_trough, row_trough = trough
    trough = column_trough | row_trough
    if not (cells.any() and trough.any()):
        return
    heights = np.where(valid, z, np.inf)
    bottom = valid & area & (z <= nd.minimum_filter(heights, 3)+ABOVE_M)
    lower = nd.minimum_filter(heights, 2*EDGE_CELLS+1)
    raised = bottom & trough & (z > lower+ABOVE_M)
    if np.count_nonzero(raised) < EDGE_CELLS:
        return
    keys, count = nd.label(cells)
    low, high = _at_opening(keys, count, cells, bottom, z)
    short = np.bincount(keys.ravel(), minlength=count+1) <= SPAN
    similar = np.isfinite(high) & (high-low <= ABOVE_M)
    gaps = cells & (short & similar)[keys]
    groups, n = nd.label(bottom | gaps)
    inside = bottom & _between_banks(z, valid)
    adequate = np.bincount(groups[inside], minlength=n+1) >= min_cells
    adequate &= np.bincount(groups[raised], minlength=n+1) >= EDGE_CELLS
    floor = bottom & adequate[groups]

    # A floor can continue through an opening only if no measured
    # step descends out of it. Two different adjacent wall heights
    # require confirmation by more than one floor contact.
    wall = valid & ~bottom
    foot = nd.minimum_filter(np.where(wall, z, np.inf), 3)
    head = nd.maximum_filter(np.where(wall, z, -np.inf), 3)
    contacts = nd.convolve(floor.astype(np.uint8), _FACES, mode='constant')
    gaps &= adequate[groups] & (nd.minimum_filter(heights, 3) >= high[keys]-ABOVE_M)
    gaps &= (foot > high[keys]+ABOVE_M) & ((head <= foot+ABOVE_M) | (contacts >= 2))

    strong = (_sustained(raised & column_trough, required=SPAN)
              | _sustained((raised & row_trough).T, required=SPAN).T)
    apart = _separates(area, valid, z, strong, keys, count, short, min_cells)
    return floor, gaps & ~apart, apart


def _divides(wall, area, valid, z):
    """Hold a short gap along a measured wall between incompatible floors."""
    cells = ~valid
    keys, count = nd.label(cells)
    water = area & valid & ~wall
    low, high = _at_opening(keys, count, cells, water, z)
    peak = nd.maximum_filter(np.where(valid & wall, z, -np.inf), footprint=_FACES)
    top = np.full(count+1, -np.inf)
    np.maximum.at(top, keys[cells], peak[cells])
    split = (high > low+ABOVE_M) & (top > high+ABOVE_M)
    split &= np.bincount(keys.ravel(), minlength=count+1) <= SPAN
    if split.any():
        components, n = nd.label(water)
        enough = np.bincount(components.ravel(), minlength=n+1) >= EDGE_CELLS
        first, last = _at_opening(keys, count, cells, water & enough[components], components)
        split &= first < last
    return split[keys]


def _clipped(wall, ends):
    """Finish a clipped wall through a fully supported terminal run."""
    result = np.zeros_like(wall)
    for step in (1, -1):
        measured = (wall & ~ends)[::step]
        for n in range(1, min(len(wall)-EDGE_CELLS, EDGE_CELLS)+1):
            anchor = measured[n:n+EDGE_CELLS].all(axis=0)
            result[::step][:n] |= anchor & ends[::step][:n].all(axis=0)
    return result


def _flanks(wall, steep, valid, z):
    """Follow compatible measured relief around the ends of a void."""
    close = steep & nd.binary_dilation(~valid, iterations=EDGE_CELLS)
    land = wall & valid
    for _ in range(EDGE_CELLS):
        extra = np.zeros_like(valid)
        for dst, src, h in ((extra, land, z), (extra.T, land.T, z.T)):
            edge = np.abs(np.diff(h, axis=0)) <= ABOVE_M
            dst[1:] |= src[:-1] & edge
            dst[:-1] |= src[1:] & edge
        land |= extra & close
    return land


def _opposite(wall, steep, valid, z):
    """Admit exposed endpoints with a matching return across the gap."""
    out = np.zeros_like(valid)
    for step in (-1, 1):
        exposed, height, seen, ridge = (a[::step] for a in (steep, z, valid, wall))
        missing = ~seen[1:-1]
        for d in range(2, min(SPAN+1, len(valid)-1)+1):
            far = (ridge[d:] | exposed[d:]) & seen[d:]
            same = np.abs(height[:-d]-height[d:]) <= ABOVE_M
            out[::step][:-d] |= exposed[:-d] & far & missing & same
            missing = missing[:-1] & ~seen[d:-1]
    return out


def _stitch(land, valid, z):
    """Follow a measured run to a compatible or higher wall.

    A single missing sample may join a narrow lip to a wider return
    without a longitudinal run. Require measured transverse extent.
    """
    out = np.zeros_like(valid)
    for step in (-1, 1):
        wall, height, seen = (a[::step] for a in (land, z, valid))
        missing = ~seen[2:-1]
        for width in range(1, min(len(wall)-3, SPAN)+1):
            n = len(wall)-width-2
            near, far = wall[1:n+1], wall[width+2:]
            rise = height[width+2:]-height[1:n+1]
            anchored = wall[:n] & (rise >= -ABOVE_M)
            if width == 1:
                thin = ~nd.minimum_filter1d(near, 3, axis=1)
                wide = nd.minimum_filter1d(far, 3, axis=1)
                faces = nd.convolve(far.astype(np.uint8), np.ones((1, 3)), mode='constant')
                anchored |= thin & wide & (rise > ABOVE_M)
                anchored |= thin & ~wide & (faces >= 2) & (np.abs(rise) <= ABOVE_M)
            linked = near & missing & far & anchored
            for offset in range(width):
                out[::step][2+offset:2+offset+n] |= linked
            missing = missing[:-1] & ~seen[width+2:-1]
    return out


def narrow_channels(surface, area, valid, z, trough, basin, exposed, ends, turns, min_cells):
    """Adjust only within reach of a measured channel, in both directions."""
    evidence = _channel(area, valid, z, trough, min_cells)
    if evidence is None:
        return surface
    floor, gaps, apart = evidence
    if not floor.any():
        return surface | apart
    wall = surface & ~(floor | gaps)
    wall |= _clipped(wall, ends) | _clipped(wall.T, turns).T
    steep = exposed & ~(basin | floor)
    wall |= _flanks(wall, steep, valid, z)
    wall |= _opposite(wall, steep, valid, z) | _opposite(wall.T, steep.T, valid.T, z.T).T
    wall |= _divides(wall, area, valid, z)
    land = wall & valid
    wall |= (_stitch(land, valid, z) | _stitch(land.T, valid.T, z.T).T) & ~gaps
    return np.where(nd.maximum_filter(floor, 2*SPAN+1), wall, surface) | apart
