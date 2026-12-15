import numpy as np
import pytest
from scratch.m3.refine import cloud, focus


def test_core_window_never_crosses_diagonal_at_one_step():
    m = np.eye(1, 3, 1, dtype=bool).repeat(3, axis=0)
    m[[0, 2]] = False
    assert focus.window(m, 2, 0).sum() == 1
    assert focus.window(m, 2, 2).sum() == 5
    assert focus.window(m, 2, 3).sum() == 9
    for a, b, c in [(m, 2, -1), (m, 0, 1), (~np.ones_like(m), 2, 1), (m, 2, np.inf)]:
        with pytest.raises(ValueError):
            focus.window(a, b, c)


def test_cloud_window_uses_local_frame_preserves_parent_rows():
    v = np.zeros(7, dtype=cloud.POINT)
    v["x"] = np.arange(-3, 4)
    v["nz"] = 1
    v["z"][3] = -25
    mat = np.eye(4)
    mat[0, 3] += 1.5
    g = dict(x0=0, y0=0, step=1)
    area = np.array([[1, 1, 1, 1, 0]], bool)
    for k in [1, 2, 8]:
        idx = np.concatenate(list(focus.select(v, mat, g, area, [-4, 4], k)))
        assert idx.tolist() == [2, 4, 5]
    v["nx"][0] = np.nan
    with pytest.raises(ValueError, match="normal"):
        list(focus.select(v, mat, g, area, [-4, 4], 1))
