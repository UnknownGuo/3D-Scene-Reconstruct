import numpy as np
import pytest
from scratch.m3.qa.blind_samples import card, pair, spread
from scratch.m3.qa.sample_score import summarize


def test_sampling_respects_stratum_and_ties():
    pts = np.array([[0.0, 0, 0], [1.0, 0, 0], [3.0, 0, 0], [3.0, 0, 0], [50.0, 0, 0]])
    mask = np.array([True, True, True, True, False])
    pick = spread(pts, mask, 4)
    assert len(set(pick)) == 4 and 4 not in pick
    assert pick == spread(pts, mask, 4)
    with pytest.raises(ValueError):
        spread(pts, mask, 5)


def test_visual_pair_is_unique_and_centred():
    tracks = dict(
        track=np.array([0, 0, 0]),
        gi=np.array([5, 15, 25]),
        xyz=np.zeros((1, 3)),
        center=np.array([[0.0, 0, 10], [2.0, 0, 10], [6.0, 0, 10]]),
        uv=np.tile([101.0, 101.0], (3, 1)),
        ray=np.array([[0.0, 0, -1], [0.0, 0, -1], [0.6, 0, -0.8]]),
        error_px=np.zeros(3),
    )
    pick = pair(
        tracks,
        0,
        dict.fromkeys(tracks["gi"], np.array([202, 202])),
        dict.fromkeys(tracks["gi"], 100.0),
    )
    assert {v["gi"] for v in pick} == {5, 25}
    src = np.zeros((101, 101, 3), np.uint8)
    src[50, 50] = [45, 234, 78]
    out = card(src, [202, 202], [101.0, 101.0], 202, 101)
    assert np.array_equal(out[50, 50], src[50, 50])


def test_paired_blind_score_keeps_missed_rays_and_abstentions():
    rows = [
        dict(id=i // 2, truth=t, review=p, signed_m=d)
        for i, (t, p, d) in enumerate(
            [
                (2, 2, 0.4),
                (2, -1, None),
                (7, 3, 0.1),
                (7, 0, 0.2),
                (1, 1, -3.0),
                (-1, 2, 0.5),
            ]
        )
    ]
    result = summarize(rows, "review")
    assert result["n"] == 5 and result["correct"] == 2
    assert (
        result["missed"]
        == result["unknown"]
        == result["wrong"]
        == result["correct_within_1m"]
        == 1
    )
    assert np.array(result["confusion"]).shape == (7, 9)
    assert result["confusion"][1][0] == result["confusion"][6][1] == 1
