"""Nearest 3D samples, scope, top-hit cells and connected review regions."""

import numpy as np
import pytest

from scratch.m3.qa.surface_support import transform, nearest, report
from scratch.m3.refine.cloud import POINT


def test_across_boundary_and_same_xy_different_height():
    g = dict(nx=3, ny=1, step=0.5, x0=10.0, y0=-4.0)
    src = np.zeros(2, dtype=POINT)
    src["x"] = [0.51, 0.25]
    src["y"] = 0.25
    src["z"] = [1, 9]
    mat = np.eye(4)
    mat[:3, 3] = [10, -4, -5]
    top = np.array([[-4.0, -4.0, -4.0]])
    mask = np.array([[True, True, False]])
    val = nearest(g, top, mask, transform(src, mat))
    np.testing.assert_allclose(val, [[0.26, 0.24, np.nan]], atol=1e-6)
    # An out-of-scope cell can supply the nearest retained observation.
    mask[0, 1] = False
    assert nearest(g, top, mask, transform(src, mat))[0, 0] == pytest.approx(0.26)
    mat[-1, -1] = 0
    with pytest.raises(ValueError):
        transform(src, mat)


def test_edge_inclusive_and_hole_does_not_contribute():
    top = np.array([[0.0, 1.0, 2.0, np.nan], [3.0, 4.0, 5.0, 6.0]])
    a = np.ones_like(top, bool)
    d = np.array([[0.25, 0.5, 3.0, np.nan], [1.0, 2.0, 8.0, 5.0]])
    kept = d <= 1
    z = report(a, top, d, kept, 0.25)
    assert z["all"]["bins_m2"] == [0.25, 0.25, 0.25, 0.25, 0.75]
    assert z["distant_components"] == 1 and z["largest_m2"] == 0.75
    assert z["no_sample"]["hit_m2"] == 1.0
    assert z["missing_m2"] == 0.25
    assert z["all"]["hit_m2"] + z["missing_m2"] == z["total_m2"]


def test_four_connected_and_empty_group():
    a = np.ones((2, 2), bool)
    t = np.zeros(a.shape)
    d = np.eye(2) * 2.1
    u = report(a, t, d, a, 0.25)
    assert u["distant_components"] == 2
    assert u["no_sample"]["p50_p95_p99_max_m"] is None
    no = report(a, t + np.nan, t + np.nan, a, 0.25)
    assert no["missing_m2"] == 1 and no["largest_m2"] == 0


@pytest.mark.parametrize("bad", [-0.1, np.nan, np.inf])
def test_refuse_invalid_distances_or_missing_hit(bad):
    a = np.ones((1, 1), bool)
    t = np.zeros(a.shape)
    with pytest.raises(ValueError):
        report(a, t, np.array([[bad]]), a, 0.25)
    with pytest.raises(ValueError):
        report(a, np.array([[np.nan]]), t, a, 0.25)


def test_malformed_points_are_not_silently_discarded():
    g = dict(nx=1, ny=1, step=0.5, x0=0.0, y0=0.0)
    for xyz in (np.zeros((0, 3)), np.array([[1, 2, np.nan]]), np.zeros((1, 2))):
        with pytest.raises(ValueError):
            nearest(g, np.ones((1, 1)), np.ones((1, 1), bool), xyz)
