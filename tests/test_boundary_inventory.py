import numpy as np
import pytest
from scratch.m3.qa import boundary_inventory as bi


def test_counting_is_set_based():
    assert bi.dedup([0, 3, 5, 5], [0, 1, 3, 4], [1, 3, 4, 5, 0]) == dict(
        EC=2, outside=3, both=[3], E=4
    )
    with pytest.raises(ValueError):
        bi.dedup([1], [2], [1])


def test_seams_ignore_diagonal_missing_and_outside_effective():
    z = np.array([[3, 7, 2], [5, 1, 5]])
    cand = np.array([[1, 2, 1], [1, 2, 1]])
    f = np.array([[21, 12, 11], [21, 15, 16]])
    assert bi.seams(z, cand, f) == {1: [1, 1], 2: [1, 0]}
    f[0, 0] = -1
    with pytest.raises(ValueError):
        bi.seams(z, cand, f)
    f[0, 0] = 13
    cand[1, :] = [2, 1, 1]
    assert not bi.seams(z, cand, f)


def test_only_shared_edge_connects():
    f = np.array([[0, 1, 2], [2, 1, 3], [3, 1, 4], [0, 5, 6]])
    a = np.array([0, 0, 3])
    b = np.array([2, 2, 2])
    assert bi.connected_sides(f, a, b) == dict(
        components=2,
        bridging=1,
        faces=3,
        total_faces=4,
        core_cells_on_connected=2,
        outer_cells_on_connected=3,
    )
    assert not bi.connected_sides(f, np.array([3]), b)["bridging"]
    assert bi.connected_sides(f, np.array([0]), np.array([0]))["bridging"] == 1


def test_nonmanifold_edge_still_connects_but_degenerate_does_not():
    f = np.array([[0, 1, 2], [2, 1, 3], [2, 1, 4]])
    p = np.arange(3)
    assert bi.connected_sides(f, p, p)["components"] == 1
    with pytest.raises(ValueError):
        bi.connected_sides(f, p, p + 1)
    f[0, 0] = 1
    with pytest.raises(ValueError):
        bi.connected_sides(f, p, p)


def test_no_core_no_object_distinguishes_rejection_from_missing_core():
    reg = np.array([[3, 1, 3], [5, 7, 1]])
    cand = np.array([[2, 2, 1], [0, 0, 0]])
    owner = np.array([[1, 1, 0], [0, 0, 0]])
    lab = np.ones((2, 3), int)
    ev = np.array([[1, 1, 2], [1, 2, 2]])
    r, (b, g) = bi.partition(cand, owner, lab, ev, reg, 0.5)
    assert r["E"]["strata_m2"] == [[0.5, 0], [0, 0.25], [0.25, 0.5]]
    assert r["outside"]["unseeded_parts"] == 2
    assert r["E"]["unseeded_parts"] == 1 and r["E"]["max_unseeded_m2"] == 0.75
    assert g["both"] == [1] and b["both"] == [2]
    lab[0, 1] = 8
    with pytest.raises(ValueError):
        bi.partition(cand, owner, lab, ev, reg, 0.5)
