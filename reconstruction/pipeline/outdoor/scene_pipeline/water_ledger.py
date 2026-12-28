"""Grid and JSON invariants shared by the initial screen and optional late review."""
import math

import numpy as np

from coreio import require

# Keep the original producer and readback constraints in metres in one place.
SHORE_CONTACT_M = 0.52
SHORE_SPAN_M = 0.45


def check_body_ledger(water, records, total, stage):
    """Check JSON records against the grid without allocating up to the largest ID."""
    body, level, wet = water['body'], water['level'], water['w'] > 0
    require(body.shape == level.shape == wet.shape and body.dtype.kind in 'iu',
            stage + ' water grid shape or ID type')
    require((body >= 0).all() and np.array_equal(body > 0, wet),
            stage + ' water ID mask')
    require(type(total) is int and total == int(wet.sum()), stage + ' water total')
    require(isinstance(records, list), stage + ' water record list')
    by_id = {}
    for record in records:
        require(isinstance(record, dict), stage + ' invalid water record')
        key, cells, z = record.get('id'), record.get('cells'), record.get('level')
        require(type(key) is int and key > 0 and key not in by_id,
                stage + ' invalid or duplicate water ID ' + str(key))
        require(type(cells) is int and cells > 0 and type(z) in (int, float)
                and math.isfinite(z), stage + ' invalid water record ' + str(key))
        by_id[key] = record
    ids, inverse, counts = np.unique(body[wet], return_inverse=True, return_counts=True)
    keys = ids.tolist()
    require(set(keys) == set(by_id), stage + ' water ID mismatch')
    for key, count in zip(keys, counts.tolist()):
        require(by_id[key]['cells'] == count, stage + ' water cell count ' + str(key))
    # The producer stores a float level per body in JSON and casts it into the grid.
    require(level.dtype.kind == 'f', stage + ' water level dtype')
    heights = np.array([by_id[key]['level'] for key in keys], dtype=level.dtype)
    z = level[wet]
    require(np.isfinite(z).all() and np.array_equal(z, heights[inverse.ravel()]),
            stage + ' mixed water levels')
