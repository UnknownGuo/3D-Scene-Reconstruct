import pytest

from scratch.m3.rf.geometry_support import paired_points


def pair():
    r = dict(freq_GHz=1.35, second=22, split="development", rt_eligible="True",
             tx_x_m=1,tx_y_m=2,tx_z_m=3,rx_x_m=10,rx_y_m=20,rx_z_m=-110)
    prior = dict(band=1.35, second=22, tx=[1,2,3], rx=[10,20,-101])
    return r, prior


def test_paired_points_use_survey_height():
    row, old = pair()
    point = paired_points([row],[old])[0]
    assert point["rx"] == [10,20,-110]
    assert point["prior_rx_shift_m"] == 9
    assert old["rx"][-1] == -101


@pytest.mark.parametrize("change", [dict(rx_x_m=9), dict(tx_y_m=0), dict(split="holdout"),
                                   dict(rt_eligible="False"), dict(rx_z_m="nan")])
def test_reject_unpaired_measurement(change):
    row, old = pair()
    with pytest.raises(ValueError):
        paired_points([dict(row,**change)],[old])


def test_reject_duplicate_seconds():
    row, old = pair()
    with pytest.raises(ValueError):
        paired_points([row,row], [old])
    with pytest.raises(ValueError):
        paired_points([row], [old,old])
