import numpy as np
import pytest

from scratch.m3.qa.proposal_cards import spaced


def test_cards_spaced_no_replacement_and_reproducible():
    pts = np.array(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [5, 0, 0],
            [9, 0, 0],
            [6, 0, 3],
            [12, 0, 0],
            [20, 0, 0],
        ]
    )
    lab = np.array([1, 1, 2, 2, 1, 3, 1, 4])
    valid = lab != 4
    opt = dict(seed=81, spacing=3, per_label=2)
    got = spaced(pts, lab, valid, np.ones(len(pts)), opt)
    np.testing.assert_array_equal(got, spaced(pts, lab, valid, np.ones(len(pts)), opt))
    assert len(got) >= 4 and len(set(got)) == len(got) and 7 not in got
    assert np.bincount(lab[got]).max() <= 2
    dist = np.linalg.norm(pts[got, None] - pts[None, got], axis=-1)
    assert (dist + np.eye(len(got)) * 3).min() >= 3
    with pytest.raises(ValueError):
        spaced(pts, lab, valid, np.zeros(len(pts)), opt)
    assert len(spaced(pts, lab, ~(lab > 0), np.ones(len(pts)), opt)) == 0
