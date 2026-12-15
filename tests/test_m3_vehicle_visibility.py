import numpy as np
import pytest

from scratch.m3.qa.vehicle_visibility import analyze


def analyze_one(heights, valid, match, label):
    return analyze(
        np.zeros(len(heights)),
        np.array(valid, bool),
        np.array(heights, float),
        np.array(match, bool),
        np.array(label, int),
        0.001,
    )


def test_isolated_vehicle_not_at_cell_centres():
    a = analyze_one([], [], [], [])
    assert a["reason"] == "no_grid_centre" and a["solo"] == 0
    assert a["gap_median_m"] is None


def test_out_of_domain_is_not_occlusion():
    a = analyze_one([np.nan], [0], [0], [8])
    assert a["reason"] == "outside" and a["outside"] == 1
    assert sum(a["cover"]) == 0


def test_class_on_top_kept_separate_from_candidate():
    a = analyze_one([4, 12, 0, 2], [1, 1, 0, 1], [0, 0, 1, 0], [3, 0, 7, 1])
    assert a["reason"] == "occluded" and a["gap_median_m"] == 4
    assert a["cover"] == [1, 1, 0, 1, 0, 0, 0, 0]
    assert a["visible"] == 0 and a["outside"] == 1
    b = analyze_one([0, 4], [1, 1], [1, 0], [7, 3])
    assert b["reason"] == "visible" and b["visible"] == 1 and b["cover"][3] == 1


def test_equal_depth_different_vehicle_not_assumed_occluded():
    a = analyze_one([0.00002], [1], [0], [7])
    assert a["ties"] == 1 and a["reason"] == "ambiguous"


@pytest.mark.parametrize(
    "first,match,label", [(3, 1, 7), (-4, 0, 3), (np.nan, 0, 0), (0, 1, 8)]
)
def test_impossible_sequence_rejected(first, match, label):
    with pytest.raises(ValueError):
        analyze_one([first], [1], [match], [label])
