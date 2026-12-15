import numpy as np
import pytest

from scratch.m3.qa import raised_context as rc


def test_retain_large_components_without_merging_their_corners():
    valid = np.array([[1, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 1]], bool)
    ids, n = rc.components(valid, 0.25, 0.75)
    assert n == 3 and ids.tolist() == [[1, 1, 0, 0], [1, 0, 2, 0], [0, 0, 2, 2]]
    for limit in (0, -1, np.nan):
        with pytest.raises(ValueError):
            rc.components(valid, 0.25, limit)


def test_unknowns_require_support_height_normal_and_real_triangle():
    reg = np.array([[3, 1, 2, 0, 1, 1, 1, 1, 1, 1, 1, 1]])
    lab = np.zeros_like(reg)
    lab[0, -1] = 1
    up = np.ones(reg.shape)
    z = np.full(reg.shape, 4.0)
    t = dict(
        face=np.arange(reg.size).reshape(reg.shape),
        up=up,
        top=z,
        terrain=up * 0,
        spread=up * 0.1,
        nearest=up * 2,
    )
    t["face"][0, 4] = -1
    t["terrain"][0, 5] = np.nan
    t["spread"][0, 6] = 0.8
    t["nearest"][0, 7] = 10
    t["top"][0, 8] = 3.0
    t["up"][0, 9] = 0.6
    cfg = dict(min_gap_m=3, max_nearest_m=9, max_spread_m=0.7)
    groups, stats = rc.population(t, reg, lab, 0.25, cfg, 0.86, 0.5)
    assert stats == dict(before=2, cells_before=3, after=1, cells_after=2)
    assert groups.tolist() == [[1, 1] + [0] * 10]
    assert lab.sum() == 1
    with pytest.raises(ValueError):
        rc.population(t, reg, lab, 0.25, cfg, 1.5, 0.5)
