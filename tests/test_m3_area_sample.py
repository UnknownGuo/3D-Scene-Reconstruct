import numpy as np
import pytest
from scratch.m3.qa.area_sample import draw, assign


def test_area_randomization_does_not_consult_predictions():
    grid = np.tile(np.arange(8), (20, 1))
    a = draw(grid, 32, 20261216)
    assert len(np.unique(a)) == 64
    assert np.array_equal(a, draw(grid & 3, 32, 20261216))
    assert ((grid.flat[a] & 3) == 1).sum() == 32
    assert ((grid.flat[a] & 3) == 3).sum() == 32
    assert not np.array_equal(a, draw(grid, 32, 20261217))


def test_no_replacements_even_when_support_fails():
    mask = np.array([True, True, False, True, False, True])
    pairs = [[], [{"gi": 5}, {"gi": 25}], [], [{"gi": 15}, {"gi": 25}]]
    assert assign(mask, pairs).tolist() == [0, 1, -1, 0, -1, 2]
    with pytest.raises(ValueError):
        assign(mask, pairs[:-1])
    with pytest.raises(ValueError):
        draw(np.array([[1, 1, 3]]), 2, 30)


@pytest.mark.parametrize("pairs", [[5], [5, 5], [0, 15], [15, 20], [5, 15, 25]])
def test_reject_bad_or_non_val_pairs(pairs):
    with pytest.raises(ValueError):
        assign(np.ones(1, bool), [[{"gi": i} for i in pairs]])


@pytest.mark.parametrize("grid", [[[0, 1]], [[3, 9]], [[3, -1]], [1, 3]])
def test_check_area_denominator(grid):
    with pytest.raises(ValueError):
        draw(np.array(grid), 1, 1)
