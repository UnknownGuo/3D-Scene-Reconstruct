import numpy as np
import pytest
from scratch.m3.refine.patch_probe import split, fit, directions


def test_camera_round_trip_including_distortion():
    k = np.array([[620.0, 0, 401], [0, 610, 300], [0, 0, 1]])
    cam = (
        7,
        "a",
        np.zeros(3),
        np.eye(3),
        k,
        np.array([-0.1, 0.02, 0.001, -0.001]),
        np.array([800, 600]),
    )
    uv = np.array([[60, 70], [401, 300], [780, 560]], float)
    rays = directions(uv, cam)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1, atol=1e-8)
    np.testing.assert_allclose(rays[1], [0, 0, 1], atol=1e-9)
    with pytest.raises(ValueError):
        directions(np.array([[801.0, 90]]), cam)


def test_vertical_column_cannot_straddle_probe_split():
    xy = np.array([[1, 2, 8], [1, 2, -93], [-1, 2, 33], [-2, 1, 11]])
    h = split(xy, dict(seed=11, salt_cell_m=5))
    assert h[0] == h[1] and h[2] == h[3]


def test_probe_is_ordered_and_missing_classes_fail():
    opt = dict(
        seed=124,
        salt_cell_m=1,
        classes=["b", "g", "t", "v"],
        min_per_split=3,
        fit_per_class=50,
        inverse_l2=5.0,
    )
    a = np.tile(np.eye(4), (150, 1))
    lab = np.argmax(a, axis=1) + 1
    xy = np.column_stack([np.repeat(np.arange(150), 4), np.ones(len(a))])
    w, b, report = fit(a, lab, xy, opt)
    assert report["agreement"] == [1.0] * 4 and report["fit_counts"] == [50] * 4
    assert np.array_equal(np.argmax(a @ w.T + b, axis=1) + 1, lab)
    m = lab != 4
    with pytest.raises(ValueError):
        fit(a[m], lab[m], xy[m], opt)
    with pytest.raises(ValueError):
        fit(a, lab, xy * 0, opt)
