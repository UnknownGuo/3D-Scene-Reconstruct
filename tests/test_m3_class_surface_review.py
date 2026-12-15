import numpy as np
import pytest

from scratch.m3.qa import class_surface_review as review


def test_rank_separately_on_either_side_of_boundary():
    m = np.array([[1, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 1]], bool)
    core = np.broadcast_to(np.array([True, True, False, False]), m.shape)
    parts, names = review.areas(m, core)
    assert names == ["K01", "K02", "P01", "P02"]
    assert parts.tolist() == [2, 3, 3, 1, 3, 1, 1, 4]
    with pytest.raises(ValueError):
        review.areas(m & False, core)
    with pytest.raises(ValueError):
        review.areas(m, core[:, 0])


def test_chosen_excludes_unpaired_reused_or_close_sites():
    x = np.array([0, 1, 4, 8, 12, 16, 19, 24])
    points = np.column_stack((x, x * 0, x + 10))
    ids = np.array([2, 5, 1, 2, 6, 6, 8, 9])
    group = np.array([1, 1, 2, 2, 2, 3, 3, 3])
    valid = np.array([1, 1, 0, 1, 1, 1, 1, 1], bool)
    fixed = [dict(xyz=[0, 0, 3], face=2)]
    opts = dict(spacing=3, per_label=3, seed=15)
    sample = review.choose(ids, points, group, valid, fixed, opts)
    assert set(sample) in ({4, 6, 7}, {5, 6, 7})
    assert sample == review.choose(ids, points, group, valid, fixed, opts)
    assert not review.choose(ids, points, group, valid & False, fixed, opts)
    assert len(set(ids[sample])) == len(sample)
    with pytest.raises(ValueError):
        review.choose(ids, points, group, valid, fixed, {**opts, "spacing": 0})


def test_coverage_retains_all_missing_height_and_denied_pair_cases():
    m = np.array([True, True, True, False])
    counts = np.array([[3, 0, 3, 3], [2, 0, 2, 2], [1, 1, 0, 0], [0, 0, 0, 0]])
    passed = np.array([True, False, False, False])
    h = np.array([2, np.nan, np.nan, 99])
    z = np.array([1, 2, 5, 100])
    ev = np.array([1, 1, 2, 0])
    raw = np.array([6, 6, 0, 0])
    row = review.metrics(m, counts, passed, h, z, ev, raw)
    assert (row["total"], row["known_ground"], row["observed"], row["inferred"]) == (
        3,
        1,
        2,
        1,
    )
    assert row["pair"] == 1 and row["at_least_two"] == 2
    assert row["relative_m"] == [2, 2, 2]
    assert row["raw_classes"] == [1, 0, 0, 0, 0, 0, 2, 0]
    assert row["vertical_span_m"] == 4
    assert review.metrics(~m & False, counts, passed, h, z, ev, raw)["relative_m"] == []
    with pytest.raises(ValueError, match="evidence"):
        review.metrics(~m, counts, passed, h, z, ev, raw)
