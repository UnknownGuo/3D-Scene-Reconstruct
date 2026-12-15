import numpy as np
import pytest

from scratch.m3.refine.visibility import classify, summarize


def test_unknown_sources_stay_exclusive_and_regions_reconcile():
    lab = np.array([1, 0, 0, 0, 0, 0, 0, 0])
    raw = np.array([1, 0, 0, 0, 0, 0, 2, 4])
    method = np.array([0, 0, 0, 0, 0, 0, 2, 6])
    seen = np.array([3, 0, 2, 3, 4, 2, 4, 6])
    labels = np.array([3, 0, 0, 0, 2, 1, 4, 5])
    ok = np.array([3, 0, 0, 0, 0, 1, 3, 5])
    state = classify(lab, raw, method, seen, labels, ok)
    assert state.tolist() == list(range(8))
    rows = summarize(
        np.array([3, 3, 5, 5, 3, 3, 1, 7, 2]), np.r_[state, 8], np.full(9, 0.25)
    )
    assert rows["E"]["total"] == 2
    assert rows["E"]["unknown"] == 1.75
    assert rows["C"]["no_surface"] == 0.25
    assert rows["EC"]["no_surface"] == 0
    for name, x in rows["E"].items():
        assert x == rows["EC"][name] + rows["outside"][name]
    with pytest.raises(ValueError):
        classify(lab, raw, method, seen, labels, ok + 1)
    with pytest.raises(ValueError):
        classify(lab, raw, method * 0, seen, labels, ok)


def test_missing_grid_cell_never_increments_unknown_area():
    row = summarize(np.array([7, 7, 2]), np.array([8, 0, 8]))["C"]
    assert (row["total"], row["unknown"], row["no_surface"]) == (3, 0, 2)
    with pytest.raises(ValueError):
        summarize(np.array([1]), np.array([9]))
