import numpy as np
import pytest
from scratch.m4.vehicle.descriptors import aligned, unit


def test_gray_axes_are_reversible_and_not_stretched():
    rgb = np.zeros((64, 80, 3), "u1")
    rgb[10:50, 20:40] = 255
    box = [[20, 10], [20, 50], [40, 50], [40, 10]]
    pair = aligned(rgb, np.array(box), 128)
    assert pair.shape == (2, 128, 128)
    assert np.array_equal(pair[0], pair[1, ::-1, ::-1])
    y, x = np.where(pair[0] > 180)
    assert 1.9 < np.ptp(x) / np.ptp(y) < 2.1
    with pytest.raises(ValueError):
        aligned(rgb, np.zeros((4, 2)), 128)


def test_reject_feature_degeneracy():
    for obj in [np.zeros((1, 2)), np.array([[1, np.nan]])]:
        with pytest.raises(ValueError):
            unit(obj)
    np.testing.assert_allclose(unit(np.array([3.0, 4.0])), [0.6, 0.8])
