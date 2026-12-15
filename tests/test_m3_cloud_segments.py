import numpy as np
import pytest
from scratch.m3.qa import cloud_segments as seg, cloud_owners as join


def test_no_infill_and_stencil_change():
    delta = np.eye(4, dtype=bool)
    domain = np.ones_like(delta)
    core = domain.copy()
    core[2:] = False
    a, x = seg.components(delta, domain, core, 0.5, 0.5, 4)
    b, y = seg.components(delta, domain, core, 0.5, 0.5, 8)
    assert x["supported_m2"] == x["smaller_m2"] == 1
    assert not a.any() and x["raw_components"] == 4
    assert np.array_equal(b > 0, delta) and y["core_areas"] == [0.5]
    assert y["areas"] == [1] and y["smaller_m2"] == 0
    with pytest.raises(ValueError):
        seg.components(delta, ~domain, core, 0.5, 0.5, 4)
    with pytest.raises(ValueError):
        seg.components(delta, domain, core, 0.5, 0.5, 6)


def test_ground_uses_physical_units_and_supported_minima():
    low = np.full((12, 12), np.inf)
    low[4:6, 4:6] = [[3, 5], [9, 39]]
    low[4:6, 6:8] = 45
    base = seg.local_floor(low, 0.5, 1, 1, 5, 2)
    assert base[4, 4] == base[4, 7] == 7
    assert np.isnan(base[0, 0]) and np.isnan(base[4, 2])
    # One real point in a coarse cell is counted once, missing cells are excluded.
    low[4, 6] = 0
    low[4, 7] = np.inf
    assert seg.local_floor(low, 0.5, 1, 1, 5, 2)[4, 4] == 7
    with pytest.raises(ValueError):
        seg.local_floor(np.full((4, 4), np.nan), 0.5, 1, 1, 5, 2)
    with pytest.raises(ValueError):
        seg.local_floor(low, 0.7, 1, 1, 5, 2)


def test_points_are_transformed_without_creating_samples():
    p = np.zeros(3, seg.ss.cloud.POINT)
    p["x"] = [0.2, 0.4, 1.4]
    p["z"] = [4, 12, 27]
    m = np.eye(4)
    m[2, 3] = -1
    g = dict(step=1, nx=4, ny=2, x0=0, y0=0)
    lo, hi = seg.extremes(g, p, m)
    assert np.array_equal(lo[0, :2], [3, 26]) and np.array_equal(hi[0, :2], [11, 26])
    assert (lo[1] == np.inf).all() and np.array_equal(np.isfinite(lo), np.isfinite(hi))
    p["y"][0] = 9
    with pytest.raises(ValueError):
        seg.extremes(g, p, m)


def test_one_to_one_majority_with_explicit_unowned_area():
    parts = np.array([[1, 1, 1, 1, 0, 0, 2, 2, 2, 2]])
    ids = np.array([[1, 1, 1, 0, 1, 0, 2, 2, 0, 0]])
    core = np.arange(10)[None, :] < 2
    d = join.overlap(parts, ids, [4, 4], [2, 0], 2, 1, 2, core)
    assert d["matched"] == 1 and d["components"][0]["match"] == 1
    assert d["components"][0]["no_candidate_m2"] == 1
    assert not d["candidates"][1]["matched"]
    with pytest.raises(ValueError):
        join.overlap(parts, ids, [4, 3], [2, 0], 2, 1, 2, core)
    with pytest.raises(ValueError):
        join.overlap(parts, ids, [4, 4], [1, 0], 2, 1, 2, core)


def test_refuse_split_and_merged_even_with_dominant_partner():
    parts = np.ones((1, 10), dtype=int)
    ids = np.array([[1] * 8 + [2] * 2])
    core = parts > 0
    one = join.overlap(parts, ids, [10], [10], 2, 1, 2, core)
    assert one["matched"] == 0 and one["components"][0]["owners"] == [1, 2]
    two = join.overlap(ids, parts, [8, 2], [8, 2], 1, 1, 2, core)
    assert two["matched"] == 0 and two["candidates"][0]["parts"] == [1, 2]
    no = join.overlap(0 * parts, ids, [], [], 2, 1, 2, core)
    assert no["matched"] == 0 and no["candidates"][0]["cluster"] is None
