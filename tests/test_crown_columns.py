import numpy as np
import pytest
from scratch.m3.refine.crown_columns import first_pair, attributes, report

opt = dict(
    min_abs_nz=0.1,
    min_span_m=0.5,
    min_clearance_m=2,
    max_ground_distance_m=8,
    max_spread_m=0.7,
    same_top_m=0.005,
)


def test_second_intersection_not_best_later_hit():
    f, t, n = first_pair(
        np.array([1, 0, 1, 1, 2]),
        np.array([9, 3, 4, 8, 7]),
        np.array([6, 1, 2, 5, 1]),
        4,
    )
    assert f.tolist() == [[3, -1], [4, 8], [7, -1], [-1, -1]] and n.tolist() == [
        1,
        3,
        1,
        0,
    ]
    assert t[1].tolist() == [2, 5] and np.isnan(t[0, 1]) and np.isnan(t[3, 0])
    with pytest.raises(ValueError):
        first_pair(np.array([4]), np.array([0]), np.array([1]), 4)


def test_underside_flags_and_censoring():
    face = np.array(
        [[0, 1], [0, 2], [0, 3], [0, -1], [0, 1], [0, 1], [0, 4], [0, 1], [0, 1]]
    )
    z = np.column_stack(
        [np.full(len(face), 10.0), [5, 5, 5, np.nan, 0.2, 9.9, 5, 5, 5]]
    )
    data = dict(face=face, z=z, normal_z=np.tile([1, -1], (len(face), 1)))
    t = dict(
        terrain=np.zeros(9),
        face=np.zeros(9),
        top=np.full(9, 10.0),
        nearest=np.ones(9),
        spread=np.zeros(9),
    )
    t["spread"][7] = 3
    t["top"][8] = 50
    a = dict(
        label_id=np.array([3, 3, 3, 0, 2], np.uint8),
        evidence_type=np.array([1, 1, 2, 0, 1], np.uint8),
    )
    result = attributes(data, np.arange(9), t, a, opt)
    assert result["status"].tolist() == [1, 2, 3, 0, 5, 6, 4, 7, 8]
    assert np.isfinite(result["thickness"]).sum() == 2
    assert np.isfinite(result["shell"]).sum() == 1
    assert np.isnan(result["height"][-2:]).all()
    summary = report(result, dict(step=0.5))
    assert sum(summary["partition_m2"].values()) == summary["area_m2"] == 2.25
    assert summary["both_observed_m"]["n"] == 1 and summary["paired_span_m"]["n"] == 2


def test_no_returns():
    f, t, n = first_pair(np.array([], int), np.array([], int), np.array([], float), 3)
    assert np.isnan(t).all() and (f == -1).all() and not n.any()
