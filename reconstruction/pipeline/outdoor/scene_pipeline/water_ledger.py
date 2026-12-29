"""Grid and JSON invariants shared by the initial screen and optional late review."""
import math

import numpy as np

from coreio import require

# Keep the original producer and readback constraints in metres in one place.
SHORE_CONTACT_M = 0.52
SHORE_SPAN_M = 0.45


def check_body_ledger(water, records, total, stage):
    """Check JSON records against the grid without allocating up to the largest ID."""
    body, level, code = water['body'], water['level'], water['w']
    require(code.ndim == 2 and code.dtype.kind in 'iu' and np.isin(code, [0, 2, 4]).all(),
            stage + ' invalid water code')
    wet = code > 0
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
    require(np.isnan(level[~wet]).all(), stage + ' dry water level')
    codes = code[wet]
    if keys:
        low = np.full(len(keys), 4, dtype='u1')
        high = np.zeros(len(keys), dtype='u1')
        np.minimum.at(low, inverse.ravel(), codes)
        np.maximum.at(high, inverse.ravel(), codes)
        require(np.array_equal(low, high), stage + ' mixed water codes')
        for key, value in zip(keys, low.tolist()):
            record = by_id[key]
            if 'source' in record:
                require(record['source'] == ('inferred' if value == 2 else 'temporary'),
                        stage + ' water source mismatch ' + str(key))
    heights = np.array([by_id[key]['level'] for key in keys], dtype=level.dtype)
    z = level[wet]
    require(np.isfinite(z).all() and np.array_equal(z, heights[inverse.ravel()]),
            stage + ' mixed water levels')


# Versioned W1 provenance. Index zero means no W1 rejection, even for a
# later disputed body. The independent barrier field remains authoritative.
REASONS = ('', 'elevated barrier', 'unknown crest gap', 'inconsistent level',
           'small component', 'no interior height support', 'non-finite level',
           'no remaining interior height support', 'shore conflicts with sparse interior')
BARRIER_REASONS = ('elevated barrier', 'unknown crest gap', 'inconsistent level')
PARTITION_VERSION = 2


def partition_schema():
    return dict(version=PARTITION_VERSION, reasons=list(REASONS))


def check_partition(water, report, candidate):
    """Validate W1 history before screening or re-screening. Never upgrade an old file."""
    if not ({'rejection', 'initial_body'} & water.keys() or 'partition' in report):
        return {}
    require(report.get('partition') == partition_schema()
            and {'initial_body', 'rejection', 'barrier'} <= water.keys(),
            'incomplete W1 partition')
    ids, reasons = water['initial_body'], water['rejection']
    require(ids.shape == reasons.shape == candidate.shape and ids.dtype == np.int32
            and (ids >= 0).all() and reasons.dtype == np.uint8 and (reasons < len(REASONS)).all(),
            'invalid W1 history grids')
    wet = water['w'] > 0
    disputed = water.get('disputed', np.zeros_like(wet))
    require(disputed.shape == candidate.shape and disputed.dtype == bool and not (wet & disputed).any()
            and np.array_equal(ids > 0, wet | disputed) and np.array_equal(ids[wet], water['body'][wet])
            and np.array_equal(reasons > 0, candidate & (ids == 0))
            and not ((ids > 0) & ~candidate).any(), 'W1 disposition mismatch')
    veto = np.isin(reasons, [REASONS.index(name) for name in BARRIER_REASONS])
    require(type(report.get('blocked')) is int and type(report.get('candidates')) is int
            and water['barrier'].dtype == bool and np.array_equal(veto, water['barrier'])
            and report.get('blocked') == int(veto.sum())
            and report.get('candidates') == int(candidate.sum()), 'W1 rejection or candidate drift')
    counts = np.bincount(reasons.ravel(), minlength=len(REASONS))
    counts[0] = 0
    lost, sizes = np.unique(ids[disputed], return_counts=True)
    pending = dict(zip(lost.tolist(), sizes.tolist()))
    require(not pending.keys() & {r['id'] for r in report['bodies']}, 'active and disputed W1 ID')
    for row in report['rejected']:
        why = row.get('reason')
        size = row.get('cells')
        require(type(size) is int and size > 0, 'invalid W1 rejection count')
        if why in REASONS[1:]:
            counts[REASONS.index(why)] -= size
        else:
            require(why == 'no corroborated water or opposing shores'
                    and type(row.get('id')) is int and pending.pop(row['id'], None) == size, 'disputed body mismatch')
    require(not counts.any() and not pending, 'incomplete W1 dispositions')
    return dict(partition=partition_schema(), candidates=report['candidates'], blocked=report['blocked'])
