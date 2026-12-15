import numpy as np
import pytest

from scratch.m3.qa.roof_spread import spread


def test_four_disjoint_real_facets_and_separation():
    ok = np.ones((21, 21), bool)
    ids = np.arange(ok.size).reshape(ok.shape)
    k = (10, 10)
    hit = spread(ok, ids, k, 6)
    assert all(p is not None and ok[p] for p in hit)
    assert len({ids[p] for p in [k] + hit}) == 5
    assert {(j >= 10, i >= 10) for j, i in hit} == {
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    }
    pts = np.array([k] + hit)
    d = np.linalg.norm(pts[:, None] - pts[None, :], axis=2)
    assert (d[~np.eye(5, dtype=bool)] >= 6).all()
    assert spread(ok, ids, k, 6) == hit
    ok[:10, :10] = False
    # Removing one corner also moves the two footprint medians. The new
    # lower-left quadrant includes real cells along the original boundary.
    shifted = spread(ok, ids, k, 6)
    assert shifted[0] is not None and ok[shifted[0]]
    y, x = np.where(ok)
    assert shifted[0][0] < np.median(y) and shifted[0][1] < np.median(x)
    assert shifted[0][0] >= 10 or shifted[0][1] >= 10
    # Remove the opposite corner to keep both medians at the original centre.
    ok[11:, 11:] = False
    y, x = np.where(ok)
    assert (np.median(y), np.median(x)) == k
    assert spread(ok, ids, k, 6)[0] is None


def test_single_face_sparse_and_foreign_grids():
    ok = np.ones((9, 9), bool)
    ids = np.zeros(ok.shape, int)
    assert spread(ok, ids, (3, 3), 1) == [None] * 4
    with pytest.raises(ValueError):
        spread(ok, ids[:2], (3, 3), 2)
    with pytest.raises(ValueError):
        spread(ok, ids, (3, 3), 0)
    ok[3, 3] = False
    with pytest.raises(ValueError):
        spread(ok, ids, (3, 3), 2)
    ids[1, 1] = -1
    with pytest.raises(ValueError):
        spread(ok, ids, (2, 2), 2)
