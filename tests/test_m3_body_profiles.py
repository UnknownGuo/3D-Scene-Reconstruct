import numpy as np
import pytest

from scratch.m3.qa import body_profiles as bp


def walls(missing=False):
    a = np.array(
        [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 0.0]]
    )
    v = np.vstack((a, a + [0, 0, 10]))
    f = []
    for i in range(4):
        if missing and i == 1:
            continue
        j = (i + 1) % 4
        f.extend([[i, j, i + 4], [j, j + 4, i + 4]])
    return v[np.array(f)]


def test_height_slice_and_open_direction():
    for partial in (False, True):
        tri = walls(partial)
        ids = np.arange(len(tri))
        for level in (2.5, 5.0, 7.5):
            t, hits = bp.section(
                tri, ids, level, np.zeros(2), np.ones(len(tri)), np.zeros(len(tri)), 0.5
            )
            assert t["observed_wall"] == t["hit"] == (54 if partial else 72)
            assert t["quadrants"] == ([0, 18, 18, 18] if partial else [18] * 4)
            assert sum(hits >= 0) == t["wall"]
    tri = walls()
    q, hits = bp.section(
        tri, np.arange(8), 5, np.zeros(2), np.full(8, 2), np.zeros(8), 0.5
    )
    assert q["hit"] == 72 and q["observed_wall"] == 0 and (hits == -1).all()


def test_first_hit_not_furthest():
    small = walls()
    big = small * [2, 2, 1]
    for tri in (np.vstack([big, small]), np.vstack([small, big])):
        lines, ids = bp.segments(tri, 5)
        j, d = bp.radial(lines, np.zeros(2), 72)
        assert j.min() >= 0 and np.all(d < 3)
        assert np.all(np.abs(tri[ids[j], 0, 0]) == 2)
    assert not len(bp.segments(small, 12)[0])
    j, d = bp.radial(np.empty((0, 2, 2)), [0.0, 0.0], 72)
    assert (j == -1).all() and np.isinf(d).all()
    with pytest.raises(ValueError):
        bp.radial(lines, [1.0, 0.0], 71)
    with pytest.raises(ValueError):
        bp.segments(small, np.nan)


def test_roof_points_do_not_bridge_voids():
    mask = np.zeros((11, 12), bool)
    assert bp.middle(mask) is None
    mask[0:7, :7] = True
    mask[3, 3] = False
    mask[7, 7] = True
    p, n, k = bp.middle(mask)
    assert mask[p] and p != (3, 3) and n == 48 and k == 2
    assert bp.middle(mask) == (p, n, k)


def test_diagnostic_does_not_promote_rejects():
    cfg = dict(
        core_min_area_m2=60,
        min_area_m2=150,
        min_wall_fraction=0.2,
        min_height_span_m=6,
        min_observed_faces=1,
    )
    r = dict(
        official=None,
        gate="reject:roof_fraction<0.1",
        sections=[dict(quadrants=[1, 2, 3, 4]) for _ in range(3)],
        direct_top_m2=103,
        surface_m2=4000,
        wall_fraction=0.95,
        span_m=50,
        observed_faces=2000,
    )
    assert all(bp.support(r, cfg).values())
    assert r["official"] is None and r["gate"] == "reject:roof_fraction<0.1"
    r["sections"][1]["quadrants"][1] = 0
    assert not bp.support(r, cfg)["all_quadrants"]
    r["sections"] = []
    assert not bp.support(r, cfg)["all_quadrants"]
