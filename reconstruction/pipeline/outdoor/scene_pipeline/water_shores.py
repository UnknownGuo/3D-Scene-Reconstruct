"""Check opposing banks from the wet grid, not the centre of a sample cloud."""

import numpy as np
from scipy import ndimage as nd

from .water_ledger import SHORE_CONTACT_M, SHORE_SPAN_M

# Keep the old minimum of three groups of eight distinct contact positions.
MIN_CONTACTS = 8
MIN_GROUPS = 3
# Original contact band and directional height groups from votes.water.
CONTACT_CELLS = 2
SECTORS = 8
CROSS = nd.generate_binary_structure(2, 1)
EIGHT = nd.generate_binary_structure(2, 2)


def review_candidate(votes):
    """Legacy projection threshold, shared to avoid witnessing a bank with wet evidence."""
    _, occ, seen, _, wet, bad, sam, ade = votes.astype('i').transpose(2, 0, 1)
    return ((wet*2 >= seen) & (wet >= 4) & (6*bad <= seen) & (sam >= 3)
            & ((ade >= 2) | (sam*3 >= seen*2)) & (occ <= seen))


def visible_dry(measured, candidate, votes):
    # An unprojected but measured ground cell can be used. A cell
    # explicitly hidden in every attempted view cannot witness a bank.
    hidden = (votes[..., 1] > 0) & (votes[..., 2] == 0)
    # Repeated majority water evidence can be ineligible for W1 because
    # of conflict or occlusion. It still cannot corroborate a dry shore.
    seen, wet = votes[..., 2], votes[..., 4].astype('i')
    likely_wet = (wet >= 2) & (2*wet >= seen)
    return measured & ~candidate & ~hidden & ~likely_wet


def _opposed(u, s, v, t):
    # A normal and the reverse of the other must be closer to parallel
    # than perpendicular, comparing dot and cross products on the grid.
    return u*v + s*t < -np.abs(u*t - s*v)


def _chain_normals(wet, shore):
    """Sum the inward unit normals of all wet faces on each observed arc."""
    y, x = np.nonzero(shore)
    labels = shore[y, x]
    dy = wet[y+1, x].astype(float) - wet[y-1, x]
    dx = wet[y, x+1].astype(float) - wet[y, x-1]
    return np.bincount(labels, dy), np.bincount(labels, dx)


def _crossings(wet, shore, closed, normals):
    """Yield paired dry coordinates along uninterrupted row runs.

    The caller pads the grid with *unobserved* cells. Thus a clipped run
    can never get a fabricated endpoint. Adjacent shore pixels on a single
    open arc are not two independent banks, even on a curved boundary.
    """
    steps = np.diff(wet.astype(np.int8), axis=1)
    row, left = np.nonzero(steps > 0)
    right = np.nonzero(steps < 0)[1] + 1
    a, b = shore[row, left], shore[row, right]
    hit = (a > 0) & (b > 0) & ((a != b) | closed)
    if not closed:
        # A gap can split a curved bank. Require opposing whole-arc
        # normals as well as opposing local endpoint normals below.
        ny, nx = normals
        hit &= _opposed(nx[a], ny[a], nx[b], ny[b])
    if not hit.any():
        return
    row, left, right = row[hit], left[hit], right[hit]
    # Estimate the inward normal at the wet-dry interface from both
    # adjacent cell centres. The crossing must be on a principal axis
    # of both normals, allowing ties on a diagonal staircase.
    def normal(axis):
        grad = nd.sobel(wet, axis=axis, mode='constant', output=np.int16)
        return (grad[row, left] + grad[row, left+1],
                grad[row, right] + grad[row, right-1])

    u, v = normal(1)
    s, t = normal(0)
    faces = ((u > 0) & (v < 0) & (u >= np.abs(s)) & (-v >= np.abs(t))
             & _opposed(u, s, v, t))
    row, left, right = row[faces], left[faces], right[faces]
    # Never accumulate small fragments from unrelated shores. Each
    # position in a group is a distinct face on its respective bank.
    labels = np.stack((shore[row, left], shore[row, right]), axis=1)
    _, ids, counts = np.unique(labels, axis=0, return_inverse=True, return_counts=True)
    for i in np.flatnonzero(counts >= MIN_CONTACTS):
        take = ids.ravel() == i
        yield (row[take], left[take]), (row[take], right[take])


def _margin_medians(wet, dry, accessible, z):
    """Reproduce the old two-cell height test solely as a conflict veto."""
    margin = nd.binary_dilation(wet, CROSS, iterations=CONTACT_CELLS, mask=accessible)
    y, x = np.nonzero(margin & dry)
    if not len(x):
        return []
    theta = np.arctan2(y-y.mean(), x-x.mean())
    labels = np.floor((theta+np.pi)*SECTORS/(2*np.pi)).astype(int) % SECTORS
    return [float(np.median(z[y[labels == t], x[labels == t]])) for t in range(SECTORS)
            if (labels == t).sum() >= MIN_CONTACTS]


def shore_evidence(wet, dry, z, level, accessible, measured):
    """Return a conservative witness of at most one pair, not a bank census.

    Only directly adjacent external faces may corroborate a water level.
    Dry holes (islands) are excluded from evidence, never filled in wet.
    """
    near = np.abs(z-level) < SHORE_CONTACT_M
    margin = _margin_medians(wet, near & measured & ~wet, accessible, z)
    conflict = len(margin) >= MIN_GROUPS and bool(np.ptp(margin) > SHORE_SPAN_M)
    contact = dry & near & nd.binary_dilation(wet, CROSS)
    if contact.any():
        contact &= ~nd.binary_fill_holes(wet, EIGHT)
    size = int(contact.sum())
    result = dict(faces=size, banks=int(size >= MIN_CONTACTS), pairs=0, crossings=0,
                  levels=[], margin_medians=margin, margin_conflict=conflict)
    if size < MIN_GROUPS*MIN_CONTACTS:
        return result, []
    shore, _ = nd.label(contact, EIGHT)
    # A completely observed rim is a single connected chain. It can
    # still supply opposing faces. An open arc alone cannot.
    closed = bool(np.all(nd.binary_fill_holes(contact, CROSS)[wet]))
    wet, shore, z = (np.pad(a, 1) for a in (wet, shore, z))
    normals = _chain_normals(wet, shore)
    best, supported = [], []
    for area, edges, height in ((wet, shore, z), (wet.T, shore.T, z.T)):
        for left, right in _crossings(area, edges, closed, normals):
            count = len(left[0])
            # The old "sectors" JSON list now contains medians of
            # disjoint spatial groups along the two observed banks.
            groups = count // MIN_CONTACTS
            sides = [height[left], height[right]]
            levels = [float(np.median(side)) for side in sides]
            medians = []
            # Include every complete block as a veto, independent of
            # traversal direction. Overlaps never add independent support.
            for side in sides:
                windows = np.lib.stride_tricks.sliding_window_view(side, MIN_CONTACTS)
                check = np.median(windows, axis=1)
                medians.extend(check[::MIN_CONTACTS].tolist())
                supported.extend((check.min(), check.max()))
            supported.extend(levels)
            if 2*groups >= MIN_GROUPS and count > result['crossings']:
                result.update(banks=2, pairs=1, crossings=count, levels=levels)
                best = medians
    # Keep geometric crossings in the record even when heights disagree.
    if conflict or (supported and np.ptp(supported) > SHORE_SPAN_M):
        return dict(result, pairs=0, conflict=True), []
    return result, best
