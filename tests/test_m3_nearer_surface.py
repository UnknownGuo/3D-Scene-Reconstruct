import numpy as np
import pytest

from scratch.m3.qa import nearer_surface as ns


def test_earlier_measurement_is_not_necessarily_blocked():
    depth = np.array([-3.0, -2.0, -3.0, -2.0, -1.0, 1.0, 1.1])
    hit = np.array([-3.0, -4.0, -0.5, np.inf, 0.0, -1.5, 0.0])
    x = ns.classify(depth, hit, 1)
    assert x.sum(axis=0).tolist() == [4, 1, 1, 1, 1, 2, 1, 1]
    counts = ns.tally(np.array([x[:4].sum(0), x[4:].sum(0)]))
    assert counts["foreground"] == 1 and counts["foreground_without_target"] == 1
    assert counts["majority_matched"] == 0
    assert counts["near_target"] == 2 and counts["matches_target"] == 1
    assert counts["no_intersection"] == 1


def test_sites_need_three_views_and_strict_majority():
    rows = np.array(
        [[2, 2, 0, 0, 0, 0, 0, 0], [2, 2, 0, 0, 0, 2, 2, 0], [5, 3, 2, 0, 0, 3, 2, 0]]
    )
    q = ns.tally(rows)
    assert q["sites"] == 3
    assert q["measured_sites"] == 2
    assert q["foreground"] == q["majority_matched"] == q["foreground_with_target"] == 1
    r = dict(
        sight=dict(
            sites=3,
            measured=14,
            by_tolerance=[
                {},
                dict(
                    at_least_three_measured=2,
                    majority_nearer=1,
                    nearer=9,
                    near=5,
                    farther=0,
                ),
            ],
        )
    )
    ns.verify_totals(q, r)
    r["sight"]["measured"] -= 1
    with pytest.raises(ValueError):
        ns.verify_totals(q, r)
    rows[0, 1] -= 1
    with pytest.raises(ValueError):
        ns.tally(rows)


def test_missing_hit_is_one_sided():
    for d, m in [(np.inf, 0), (np.nan, np.inf), (0, np.nan), (0, -np.inf)]:
        with pytest.raises(ValueError):
            ns.classify(np.array([d]), np.array([m]), 1)
    assert ns.tally(np.empty((0, 8), int))["measured"] == 0


def test_cast_uses_distance_not_z():
    class Value:
        def __init__(self, x):
            self.x = x

        def numpy(self):
            return self.x

    class Mesh:
        def cast_rays(self, rays, nthreads):
            assert rays.dtype == np.float32 and nthreads > 0
            assert np.allclose(rays[0], [1, 1, 0, 0.6, 0, 0.8])
            return dict(
                t_hit=Value(np.array([2.0])), primitive_ids=Value(np.array([5]))
            )

    d, f = ns.cast(Mesh(), np.array([1, 1, 0]), np.array([[4, 1, 4]]))
    assert f[0] == 5 and d[0] == -3.0
