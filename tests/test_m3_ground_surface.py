import numpy as np
import pytest
from scratch.m3.qa import ground_surface as s


def test_block_near_and_own_face_exclusion():
    query = np.array([[-1.0, 10.0], [64.0, 4.0]])
    ref = np.array(
        [[-34.0, 34.0], [5.0, 10.0], [130.0, 54.0], [51.0, 4.0], [-39.0, 3.0]]
    )
    mask = s.excluded(query, np.array([5, 1]), ref, np.array([1, 2, 5, 6, 7]), 35, 12)
    assert mask.tolist() == [
        [True, True, True, False, False],
        [True, False, False, True, False],
    ]
    with pytest.raises(ValueError):
        s.excluded(query, np.array([5, 1]), ref, np.array([1, 2, 5, 6, 7]), 35, -1)


def test_restore_only_fully_allowed_faces():
    table = np.array([[6, -1, 3, 4], [6, 7, 8, 4]])
    assert s.unanimous_sources(table, np.array([0, 3, 4, 5])).tolist() == [6, 7]
    for invalid in ([0], [0, 1, 4], [3, 3, 7], [5, 0], [88]):
        with pytest.raises(ValueError):
            s.unanimous_sources(table, np.array(invalid))


def test_block_scores_use_distinct_training_set_per_query():
    xy = np.array([[10.0, 0.0], [110.0, 0.0]])
    r = np.array([[10.0, 0.0], [110.0, 0.0], [210.0, 0.0], [310.0, 0.0], [410.0, 0.0]])
    opt = dict(
        sight=dict(max_views=3, min_views=3, min_agreement=2 / 3),
        neighbours=3,
        split=dict(salt_cell_m=35),
        exclusion_m=12,
    )
    ref = (
        s.gl.normalize(np.c_[np.ones(5), np.arange(5) / 10]),
        np.array([5, 2, 2, 2, 2]),
        np.arange(5),
    )
    pool = np.array([[1.0, 0.0], [1.0, 0.0]])
    data = (
        np.repeat(pool[:, None, :], 3, axis=1),
        np.array([[1, 2, 3], [3, 6, 8]]),
        pool,
    )
    pred, denied = s.blockscores(
        data, xy, np.array([15, 17]), ref, r, np.arange(5), opt
    )
    assert denied.tolist() == [1, 1] and pred["agreed"].tolist() == [2, 0]
    with pytest.raises(ValueError):
        s.blockscores(data, xy, np.array([15, 17]), ref, r[:-1], np.arange(4), opt)
