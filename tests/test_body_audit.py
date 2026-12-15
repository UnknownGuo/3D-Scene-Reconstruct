import numpy as np
import pytest

from scratch.m3.qa.body_audit import check_row, summarize


def test_no_rejected_body_can_gain_a_production_id():
    r = dict(instance_id="0", n_faces=2, status="reject:roof")
    ids = np.array([1, 2])
    assert check_row(r, ids, np.zeros(3), False, "roof", 5) == 0
    with pytest.raises(ValueError):
        check_row(r, ids, np.zeros(3), True, "", 5)
    with pytest.raises(ValueError):
        check_row(r, ids, np.arange(3), False, "roof", 5)
    r.update(status="accepted", instance_id="5")
    assert check_row(r, ids, np.full(3, 5), True, "", 5) == 5
    with pytest.raises(ValueError):
        check_row(r, ids, np.full(3, 5), True, "", 6)


def test_wall_evidence_and_roof_area_do_not_mix():
    points = np.array(
        [[0, 0, 50], [1, 0, 10], [0, 1, 10], [-1, 0, 10], [0, -1, 10]], float
    )
    result = summarize(
        points,
        np.array([3, 20, 20, 20, 20]),
        np.array([1, 0, 0, 0, 0]),
        points[:, 2],
        np.array([2, 2, 1, 1, 1]),
        0.5,
    )
    assert result["observed_wall_by_quadrant_m2"] == [0, 20, 20, 20]
    assert result["wall_m2"] == 80 and result["gate_roof_fraction"] == pytest.approx(
        3 / 83
    )
    assert (
        result["upper_horizontal_projected_m2"] == 3 and result["roof_observed_m2"] == 0
    )
