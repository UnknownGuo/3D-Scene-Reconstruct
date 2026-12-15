import copy

import numpy as np
import pytest

from scratch.m3.qa import periphery_review as out
from scratch.m3.qa import surface_pairs as sp


def fixture():
    t = dict(
        tile=[0, 1],
        total=4.0,
        missing=1.0,
        unknown=0.50,
        observed=2.0,
        inferred=0.5,
        partial=True,
        building_p95_m=None,
        classes=[0, 0, 0, 0.25, 0, 0, 0, 0],
    )
    a = dict(
        tile=[0, 1],
        cells=16,
        missing=4,
        sight=dict(
            sites=4,
            by_tolerance=[{}, dict(majority_nearer=1, at_least_three_measured=2)],
        ),
        ledger=dict(gap_no_depth_or_fusion=3),
        transition=3,
        transition_jump=2,
        flat_transition=1,
        flat_transition_jump=0,
    )
    return t, a


def test_rank_with_ties_and_shuffled_coordinates():
    t, a = fixture()
    u, b = copy.deepcopy(t), copy.deepcopy(a)
    u["tile"] = b["tile"] = [1, 1]
    b["sight"]["by_tolerance"][1] = dict(majority_nearer=0, at_least_three_measured=0)
    rows = out.join([t, u], [b, a], 0.25)
    assert rows[0]["foreground"] == 0.5 and rows[1]["foreground"] is None
    assert [x["id"] for x in rows] == ["P01", "P02"]
    assert all("missing_m2" in x["review"] for x in rows)
    assert (
        "unrepresented" in rows[1]["review"]
        and "unrepresented" not in rows[0]["review"]
    )
    assert all("flat_jump" not in x["review"] for x in rows)
    with pytest.raises(ValueError):
        out.join([u, t], [a, b], 0.25)
    with pytest.raises(ValueError):
        out.join([t, u], [a, a], 0.25)
    with pytest.raises(ValueError):
        out.join([t, t], [a, b], 0.25)


def test_separate_partial_ranking_and_reject_foreign_ledger():
    t, a = fixture()
    u, b = copy.deepcopy(t), copy.deepcopy(a)
    u["tile"] = b["tile"] = [5, 1]
    u.update(partial=False, total=10.0, observed=8.0)
    b.update(cells=40)
    rows = out.join([t, u], [a, b], 0.25)
    assert all("missing_rate" in r["review"] for r in rows)
    assert rows[1]["missing_rate"] == 0.1
    with pytest.raises(ValueError):
        out.join([t], [a], 1)
    a["sight"]["by_tolerance"][1]["majority_nearer"] = 3
    with pytest.raises(ValueError):
        out.join([t], [a], 0.25)


def test_missing_gets_no_invented_surface():
    all_cells = np.ones((7, 7), bool)
    none = ~all_cells
    hit = np.zeros_like(all_cells)
    hit[3, 0] = True
    assert out.choose(all_cells, none, 0.5) is None
    assert out.choose(none, hit, 0.5) is None
    assert out.choose(all_cells, all_cells, 0.5) == (3, 3, 0.0)
    j, i, r = out.choose(~hit, hit, 0.5)
    assert (j, i) == (3, 0) and r > 0


def test_truthful_masks():
    lab = np.array([[8, 0, 1, 3, 1]], dtype="u1")
    flags = np.array([[0, 2, 1, 0, 0]])
    use = np.array([[1, 1, 1, 1, 0]], bool)
    d = out.masks(use, lab, np.zeros_like(lab), np.full(lab.shape, 3.0), 3, flags, use)
    for k, ix in dict(
        high_m=[2],
        gap_rim=[0],
        unknown_rate=[1],
        foreground=[1],
        unrepresented=[2],
        tree_rate=[3],
        flat_jump=[1, 2, 3],
        observed_rate=[1, 2, 3],
    ).items():
        assert np.flatnonzero(d[k]).tolist() == ix


def test_point_identity_and_angle():
    tri = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    assert np.allclose(sp.check_xyz(tri, np.array([[0.2, 0.2, 0]])), [[0, 0, 1]])
    for p in ([[1.0, 1.0, 0.0]], [[0.2, 0.2, 0.025]], [[1.0, 1.0, np.nan]]):
        with pytest.raises(ValueError):
            sp.check_xyz(tri, np.array(p))
    u = ({"gi": 5}, np.array([0, 0, 1]), 1.0)
    v = ({"gi": 15}, np.array([0, 0, 1]), 1.0)
    w = ({"gi": 25}, np.array([1, 0, 0]), 2.0)
    assert not sp.select_pair([u, v], 12)
    assert sp.select_pair([u, w], 12) == [{"gi": 25}, {"gi": 5}]
    with pytest.raises(ValueError):
        sp.select_pair([u, u], 12)
    with pytest.raises(ValueError):
        sp.select_pair([u, w], np.nan)
