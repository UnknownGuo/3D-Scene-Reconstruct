import numpy as np
import pytest
from scratch.m3.qa.building_appearance import feature_vote


def fixture():
    s = dict(
        score=np.array(
            [
                [0, 0.15, 0.84, 0.01],
                [0.9, 0.1, 0, 0],
                [0.15, 0.2, 0.65, 0],
                [0, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
        ),
        positive=np.array(
            [
                [0, 0, 2, 0],
                [1, 0, 0, 0],
                [0, 0, 2, 0],
                [0, 0, 0, 0],
                [0, 0, 2, 0],
                [0, 0, 0, 3],
            ]
        ),
        sightlines=np.array([4, 3, 9, 0, 2, 4]),
        sectors=np.array([3, 1, 3, 0, 2, 4]),
    )
    opt = dict(min_sector_count=2, min_score=0.66, min_sightlines=3)
    return s, opt


def test_no_forced_class_when_directions_or_views_missing():
    s, opt = fixture()
    assert feature_vote(s, opt).tolist() == [3, 0, 0, 0, 0, 4]


@pytest.mark.parametrize(
    "defect",
    ["nan", "unbalanced", "extra_sectors", "out_of_range", "ambiguous", "shape"],
)
def test_foreign_classifier_or_counts_fail_closed(defect):
    s, opt = fixture()
    if defect == "nan":
        s["score"][0, 1] = np.nan
    if defect == "unbalanced":
        s["score"][0, 1] = 0
    if defect == "extra_sectors":
        s["sectors"][1] = 4
    if defect == "out_of_range":
        s["positive"][0, 0] = 4
    if defect == "ambiguous":
        opt["min_score"] = 0.5
    if defect == "shape":
        s["score"] = s["score"][:, :-1]
    with pytest.raises(ValueError):
        feature_vote(s, opt)
