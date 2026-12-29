"""Sparse, replayable W2 observations in canonical frame order.

The column is a position in the ordered footprint, not a global grid ID.
Row lengths come from the view log. Store only projected rays. Each usable
ray has five flags and a direction, including a distinct overhead value.
"""

import hashlib

import numpy as np

from coreio import require

FIRST, SECOND, CLASH, DRY, NEAR = (1 << i for i in range(5))
SHIFT = 5
HEAD = 8  # Vertical view, beyond the eight directional bins.
HIDDEN = (HEAD + 1) << SHIFT


def encode(ix, keep, attributes, near, directed, bins):
    """One sorted row from the projector before aggregation."""
    directions = np.full(len(attributes), HEAD, np.uint16)
    directions[directed] = bins
    _, first, second, clash, dry = attributes.T
    code = np.full(len(ix), HIDDEN, np.uint16)
    code[keep] = ((directions << SHIFT) | (FIRST * first) | (SECOND * second)
                  | (CLASH * clash) | (DRY * dry) | (NEAR * near))
    require(not len(ix) or ix[-1] <= np.iinfo(np.uint32).max, 'oversized water footprint')
    return ix.astype(np.uint32), code


def pack(rows):
    """Sorting by frame name makes a different projection order immaterial."""
    ordered = [row for _, row in sorted(rows.items())]
    if not ordered:
        return dict(ray_cell=np.empty(0, np.uint32), ray_code=np.empty(0, np.uint16))
    cells, codes = zip(*ordered)
    return dict(ray_cell=np.concatenate(cells), ray_code=np.concatenate(codes))


def _uniform(counts, views):
    """Compact counters suffice only for a forced assignment to a frame group.

    At each of the three stages all nonempty frame/cell pairs must be
    present. Therefore the active frames and active cells determine every
    pair. Within a cell, classifications must be unanimous. No frame is
    assigned a made-up direction in this group-only representation.
    """
    for i in range(3):
        by_frame = np.array([row[i+1] for row in views], dtype=np.int64)
        by_cell = counts[:, i]
        frames, cells = by_frame > 0, by_cell > 0
        require((by_frame[frames] == cells.sum()).all() and (by_cell[cells] == frames.sum()).all(),
                'missing individual water rays for mixed coverage')
    require(np.all((counts[:, 2:8] == 0) | (counts[:, 2:8] == counts[:, 1:2])),
            'missing individual water rays for mixed classifications')
    return dict(version=1, kind='unanimous group')


def verify(raw, views):
    """Check both margins against the same mutually exclusive observations."""
    fields = {'ray_cell', 'ray_code'} & raw.keys()
    if not fields:
        return _uniform(raw['count'], views)
    require(len(fields) == 2, 'incomplete water ray record')
    cells, codes = raw['ray_cell'], raw['ray_code']
    require(cells.dtype == np.uint32 and codes.dtype == np.uint16
            and cells.ndim == 1 and cells.shape == codes.shape
            and len(cells) == sum(row[1] for row in views), 'invalid water ray columns')
    n = len(raw['indices'])
    counts = np.zeros((n, 9), np.int32)
    angles = np.zeros((n, HEAD), np.int32)
    yes = np.zeros_like(angles)
    start = 0
    for _, total, usable, wet in sorted(views):
        stop = start + total
        col, code = cells[start:stop], codes[start:stop]
        start = stop
        require(not total or (col[-1] < n and np.all(col[1:] > col[:-1])),
                'duplicate or foreign water ray')
        visible = code != HIDDEN
        use, flags = col[visible], code[visible]
        direction = flags >> SHIFT
        first, second, clash, dry, near = ((flags & bit) != 0 for bit in (FIRST, SECOND, CLASH, DRY, NEAR))
        positive = first | second
        require((direction <= HEAD).all() and not np.any(positive & (clash | dry)),
                'invalid water ray flags')
        require(len(use) == usable and positive.sum() == wet, 'different frame observations')
        counts[col, 0] += 1
        counts[col[~visible], 8] += 1
        counts[use, 1] += 1
        counts[use, 2:8] += np.column_stack((positive, first, second, clash, dry, near))
        directed = direction < HEAD
        angle = (use[directed], direction[directed])
        angles[angle] += 1
        yes[angle] += positive[directed]
    for name, result in (('count', counts), ('azimuth', angles), ('yes', yes)):
        require(np.array_equal(result, raw[name]), 'different water rays for ' + name)
    digest = hashlib.sha256()
    for values in (cells, codes):
        digest.update(values.tobytes())
    return dict(version=1, kind='individual rays', digest=digest.hexdigest())
