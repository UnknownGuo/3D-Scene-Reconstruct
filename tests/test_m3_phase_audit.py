import numpy as np
import pytest
from scratch.m3.qa import phase_audit as ph


def test_full_footprint_is_used_once_per_phase():
    bins = np.zeros((2, 2, 27), int)
    m = np.zeros((2, 9, 9), int)
    ph.accumulate(
        bins,
        m,
        np.array([1, 0, 0]),
        np.array([0, 1, 8]),
        np.array([[0, 8], [1, 2], [1, 8]]),
        np.array([[0, 0], [1, 2], [1, 0]]),
    )
    aggregate = ph.reduce_zones(bins)
    ans = ph.summarize(aggregate["E"], 0.25)
    assert ans["estimate"] == dict(
        total=0.75,
        observed=0.25,
        inferred=0.125,
        missing=0.25,
        unknown=0.125,
        classes=[0.125, 0.25, 0.125, 0, 0, 0, 0, 0],
    )
    assert ans["min"]["missing"] == 0 and ans["max"]["missing"] == 0.25 * 2
    assert np.array_equal(aggregate["E"], aggregate["EC"] + aggregate["outside"])
    assert m[0, 8, 1] == m[0, 8, 8] == m[1, 0, 8] == 1
    bad = bins.copy()
    bad[0, 0, 1] = 1
    with pytest.raises(ValueError):
        ph.summarize(bad[0], 0.25)
    with pytest.raises(ValueError):
        ph.summarize(np.ones((2, 27), int), 0.25)


def test_preserve_core_and_outer_grid_areas_without_double_counting():
    g = dict(nx=4, ny=2, step=0.5, x0=-1, y0=-0.5)
    r = np.array([[0, 1, 3, 7], [3, 2, 5, 1]])
    a = ph.partition(g, r, dict(tile_m=100, band_m=2, partial_below=0.25))
    assert a.tolist() == [[-1, 1, 0, 0], [0, -1, 2, 2]]


def test_bad_tile_ids_and_original_fail_closed():
    with pytest.raises(ValueError):
        ph.accumulate(
            np.zeros((1, 1, 27), int),
            np.zeros((1, 9, 9), int),
            np.array([-1]),
            np.array([1]),
            np.array([[1]]),
            np.array([[1]]),
        )
    total = dict(
        total=2.0,
        missing=0.0,
        unknown=0.0,
        observed=1.0,
        inferred=1.0,
        classes=[0, 2, 0, 0, 0, 0, 0, 0],
    )
    with pytest.raises(ValueError):
        ph.verify_table(total, dict(total, missing=1))
