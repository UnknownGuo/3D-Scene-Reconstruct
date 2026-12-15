"""Unassigned projections cannot create new instances or change sampling thresholds."""

import numpy as np
import pytest
from scratch.m3.qa import unseeded_projection as up, unseeded_views as uv


def test_reference_area_in_plan_has_no_diagonal_merges():
    mask = np.eye(4, dtype=bool)
    mask[0, 1] = True
    labels, n, ids = up.shortlist(mask, 0.25, 0.75)
    assert n == 3 and ids.tolist() == [1] and labels.max() == n
    assert up.shortlist(mask, 0.25, 50)[2].tolist() == [1]
    assert not len(up.shortlist(~np.ones_like(mask), 1, 3)[2])
    with pytest.raises(ValueError):
        up.shortlist(mask, 0, 1)


def test_fixed_spread_skips_repeated_faces_and_tiny_areas():
    mask = np.ones((8, 8), bool)
    assert len(up.samples(mask, np.ones((8, 8), int), 3)) == 1
    sel = up.samples(mask, np.arange(64).reshape(8, 8), 3)
    assert len(sel) == 5
    assert all(
        np.linalg.norm(np.subtract(a, b)) >= 3 for a in sel for b in sel if a != b
    )
    with pytest.raises(ValueError):
        up.samples(np.eye(2, dtype=bool), np.ones((2, 2), int), 1)


def test_count_visible_cells_not_repeated_triangles():
    ids = np.array([0, 0, 1, 2])
    stats = up.summarize(
        ids,
        0.25,
        np.array([2, 1, 1]),
        np.array([True, False, False]),
        np.array([True, True, False]),
        np.array([1, 0, 4]),
    )
    assert stats == dict(
        m2=1,
        observed_m2=0.5,
        high_horizontal_m2=0.5,
        far_m2=0.25,
        appearance_m2=[0.25, 0.5, 0, 0, 0.25],
        unique_faces=3,
    )
    with pytest.raises(ValueError):
        up.summarize(ids - 1, 0.25, *([np.ones(3)] * 4))


def test_distinct_faces_separation_and_control_exclusion():
    ids = np.arange(12)
    ids[5] = 4
    p = np.column_stack([np.arange(12) * 4, np.zeros(12), np.zeros(12)])
    p[6] = p[7] + 0.5
    strata = np.array([0, 1, 0, 0, 2, 1, 3, 4, 0, 2, 0, 0])
    ctl = [dict(face=2, xyz=p[3].tolist())]
    pairs = [[]] + [[0, 1]] * 11
    opt = dict(seed=4, per_label=2, spacing=3)
    a = uv.choose(ids, p, strata, pairs, ctl, opt)
    assert uv.choose(ids, p, strata, pairs, ctl, opt) == a
    assert len(a) > 3 and {0, 2, 3}.isdisjoint(a)
    assert not {6, 7}.issubset(a) and not {4, 5}.issubset(a)
    assert np.bincount(strata[a]).max() <= 2
    with pytest.raises(ValueError):
        uv.choose(ids, p, strata, [], ctl, opt)


def test_two_views_are_not_sufficient_for_a_pair():
    mask = np.ones(4, bool)
    ct = np.array([[1, 0, 1, 1], [0, 0, 0, 0], [2, 0, 2, 2], [3, 1, 2, 2]])
    passed = np.array([0, 0, 1, 0], bool)
    assert uv.distribution(mask, ct, passed) == dict(
        total=4, in_frame=3, first=3, quality=3, at_least_two=2, pair=1
    )
    passed[1] = True
    with pytest.raises(ValueError):
        uv.distribution(mask, ct, passed)
