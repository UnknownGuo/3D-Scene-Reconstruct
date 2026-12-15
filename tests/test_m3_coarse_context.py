import numpy as np
import pytest
from scratch.m3.qa import coarse_context as cc


def test_block_centers_are_existing_cells_and_do_not_join_touching_corners():
    m = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 1]], bool)
    keys, centres = cc.blocks(m, 6)
    assert np.bincount(keys).tolist() == [3, 1, 3]
    assert keys[centres].tolist() == [0, 1, 2]
    assert centres.tolist() == [0, 3, 6]
    with pytest.raises(ValueError):
        cc.blocks(m, 2.5)
    with pytest.raises(ValueError):
        cc.blocks(m & False, 2)


def test_camera_diversity_does_not_duplicate_direction_or_use_evaluation_data():
    rows = [
        (1, 1, np.array([1.0, 0, 0])),
        (2, 2, np.array([1.0, 0, 0])),
        (2, 3, np.array([0.0, 1, 0])),
        (3, 4, np.array([0.0, 0, 1])),
    ]
    assert [r[1] for r in cc.diverse(rows, 12, 4)] == [4, 2, 3]
    assert [r[1] for r in cc.diverse(rows, 12, 2)] == [4, 2]
    with pytest.raises(ValueError):
        cc.diverse(rows + rows, 12, 4)
    for bad in (5, 10):
        with pytest.raises(ValueError):
            cc.diverse([(1, bad, np.array([1.0, 0, 0]))], 12, 4)


def test_one_vote_per_view_all_views_form_denominator():
    p = np.array([[2, 2], [2, 2], [6, 6], [2, 2], [2, 6]])
    assert cc.agree(p[:4], 3, 2 / 3, 7) == 2
    assert cc.agree(p[:2], 3, 2 / 3, 7) == 0
    assert cc.agree(p, 3, 2 / 3, 7) == 0
    assert cc.agree(p[:0], 3, 2 / 3, 7) == 0
    with pytest.raises(ValueError):
        cc.agree(p * 0, 3, 2 / 3, 7)


def test_score_reassembly_checks_indices_ties_and_empty_blocks():
    opt = dict(windows_m=[10, 20], min_views=3, min_agreement=2 / 3)
    counts = np.array([0, 3, 1])
    keys = np.array(
        [[g, v, k] for g, n in enumerate(counts) for v in range(n) for k in range(2)],
        int,
    )
    logits = np.tile([0.0, 4.0, 1.0], (len(keys), 1))
    assert cc.votes(keys[::-1], logits[::-1], counts, opt, 3).tolist() == [0, 2, 0]
    with pytest.raises(ValueError, match="index"):
        cc.votes(np.zeros_like(keys) + keys[0], logits, counts, opt, 3)
    with pytest.raises(ValueError, match="tied"):
        cc.votes(keys, logits * 0, counts, opt, 3)
    with pytest.raises(ValueError):
        cc.votes(keys[:-1], logits[:-1], counts, opt, 3)
