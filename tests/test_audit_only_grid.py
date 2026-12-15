import numpy as np
import pytest
from scratch.m3.qa.reference_grid import catalog, fine_grid, raster_window, update
from scratch.m3.qa.compare_relief import changes


def test_grid_masks_inherit_area_and_use_centres():
    grid = dict(x0=-4, y0=5, nx=3, ny=2, step=2)
    mask = np.array([[True, False, True], [False, False, False]])
    g, m = fine_grid(grid, dict(E=mask), 4)
    assert (g["ny"], g["nx"]) == (8, 12)
    assert m["E"].sum() * g["step"] ** 2 == mask.sum() * grid["step"] ** 2
    ((sl, xy),) = raster_window(g, [-10, -8], [30, 40])
    assert xy.shape[:2] == m["E"][sl].shape
    assert np.allclose(xy[0, 0], [-3.75, 5.25])
    assert not list(raster_window(g, [50.0, 1.0], [60.0, 2.0]))
    with pytest.raises(ValueError):
        fine_grid(grid, dict(E=mask), 0)


def test_top_layers_keep_nearest_and_stable_ties():
    z = np.array([-100.0, np.nan, -33.0, 0.0])
    ids = np.array([2, 0, 2, 2])
    classes = np.array([1, 0, 1, 1])
    update(z, ids, classes, np.array([-10.0, -90.0, -33.0, np.nan]), np.full(4, 3), 8)
    assert np.array_equal(ids, [8, 8, 2, 2])
    assert np.array_equal(z, [-10.0, -90.0, -33.0, 0.0])
    assert np.array_equal(classes, [3, 3, 1, 1])
    with pytest.raises(ValueError):
        catalog(["received_visual_ground_or_road"], "buildings")
    with pytest.raises(ValueError):
        catalog(["vegetation"], "broad")


def test_missing_neighbours_and_jumps_do_not_hide_discrepancies():
    a = np.zeros((7, 7))
    a[3, 0] = np.nan
    a[:, 6] = 12.0
    b = np.zeros_like(a)
    b[2, 1] = 6
    b[1, 3] = 2
    b[4, 5] = 1
    b[0, 2] = np.nan
    valid, d, jump, big = changes(a, b, 1.0)
    assert valid.sum() == 47 and big.sum() == 9
    assert jump[2, 1] and not jump[1, 3]
    assert d[4, 5] == 1.0 and not big[4, 5] and jump[4, 5]
    assert not big[0, 2] and not big[3, 0]
    with pytest.raises(ValueError):
        changes(a, b[:6], 1.0)
