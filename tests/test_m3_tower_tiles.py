import numpy as np
import pytest

from scratch.m3.qa import tower_tiles as tt


def test_relative_positions_and_transparent_gaps():
    pos = np.array([11, 13, 31, 32])
    checks = np.array(
        [[0, 0, 0, 0, 0], [0, 0, 0, 1, 1], [1, 1, 1, 1, 1], [1, 0, 1, 0, 0]], bool
    )
    expected = ["W60", "000", "10P"]
    assert tt.tile(pos, 10, checks) == expected
    assert tt.tile(pos + 42, 10, checks) == expected
    assert tt.tile(pos[::-1], 10, checks[::-1]) == expected


def test_recover_all_meaningful_conditions():
    values = np.array([x for x in range(32) if x & 16 == 0 or x & 8])
    rules = (values[:, None] & (1 << np.arange(5))) != 0
    rows = tt.tile(np.arange(len(values)), len(values), rules)
    assert len(rows) == 1
    assert [int(c, 36) - 1 for c in rows[0]] == values.tolist()


@pytest.mark.parametrize("pos", [[0, 0], [-1, 10], [1.5, 2.5], []])
def test_cannot_add_or_overwrite_cells(pos):
    with pytest.raises(ValueError, match="bad tile cells"):
        tt.tile(np.asarray(pos), 10, np.zeros((len(pos), 5), bool))


def test_cannot_claim_same_face_without_depth():
    with pytest.raises(ValueError, match="bad tile cells"):
        tt.tile(np.array([1]), 3, np.array([[1, 1, 1, 0, 1]], bool))
    with pytest.raises(ValueError, match="bad tile cells"):
        tt.tile(np.array([1]), 3, np.ones((1, 4), bool))
