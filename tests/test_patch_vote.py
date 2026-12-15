import json
from pathlib import Path

import numpy as np
import pytest
from scratch.m3.refine.patch_vote import aggregate, bilinear, decide

opt = json.loads(
    (
        Path(__file__).resolve().parents[1] / "scratch/m3/refine/patch_vote.json"
    ).read_text()
)


def test_patch_alignment_and_edges():
    logits = np.arange(16).reshape(2, 2, 4)
    np.testing.assert_array_equal(
        bilinear(logits, np.array([[0.5, 0.5]])), [[6, 7, 8, 9]]
    )
    np.testing.assert_array_equal(
        bilinear(logits, np.array([[0.0, 0.0]])), [[0, 1, 2, 3]]
    )
    with pytest.raises(ValueError):
        bilinear(logits, np.array([[1.0, 0.0]]))


def test_repeat_flights_do_not_overrule_other_directions():
    sums = np.array([[[90.0, 10, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]])
    n = np.array([[100, 1, 0]])
    result = aggregate(sums, n, opt)
    np.testing.assert_allclose(result["score"], [[0.45, 0.05, 0.5, 0]])
    assert result["positive"].tolist() == [[1, 0, 1, 0]]
    with pytest.raises(ValueError):
        aggregate(sums, n + 1, opt)


def test_reject_uncorroborated_vegetation_roof_and_low_wall():
    stats = {
        "sightlines": np.full(6, 10),
        "positive": np.full((6, 4), 2),
        "score": np.eye(4)[[0, 0, 2, 2, 2, 2]],
    }
    ctx = dict(
        positive=np.array([0, 0, 3, 4, 0, 8]),
        views=np.full(6, 8),
        near_wall=np.ones(6, bool),
        wall_votes=np.array([2, 1, 0, 0, 0, 0]),
        wood_votes=np.zeros(6),
        height=np.array([7, 3, 8, 7, 8, 9]),
        nz=np.zeros(6),
        roof=np.array([0, 0, 1, 0, 0, 0], bool),
        rough=np.ones(6, bool),
        near_tree=np.zeros(6, bool),
        excess=np.full(6, 15),
    )
    stats["positive"][-1, 2] = 1
    assert decide(stats, ctx, opt).tolist() == [1, 0, 0, 3, 0, 0]
