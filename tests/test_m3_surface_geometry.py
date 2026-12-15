from functools import wraps
import subprocess
import sys

import numpy as np
import pytest

from scratch.m3.refine.geometry import (
    contains,
    coords,
    coverage,
    face_stats,
    scene,
    topdown,
    residual,
)


def isolated(fn):
    """Isolate Open3D's native modules from the import-laziness regression."""

    @wraps(fn)
    def run():
        script = (
            "import runpy; runpy.run_path("
            + repr(__file__)
            + ")["
            + repr(fn.__name__)
            + "].__wrapped__()"
        )
        subprocess.run([sys.executable, "-c", script], check=True)

    return run


@isolated
def test_global_vertical_hits_and_holes():
    grid = dict(x0=0, y0=0, step=1, nx=3, ny=2)
    p = coords(grid)
    mask = np.ones((2, 3), bool)
    v = np.array(
        [
            [0.0, 0.0, 0.0],
            [2, 0, 0],
            [2, 2, 0],
            [0, 2, 0],
            [0, 0, 1],
            [1.25, 0, 1],
            [0, 1.25, 1],
        ]
    )
    f = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]])
    s = scene(v, f)
    edge, area, n = face_stats(v, f)
    assert np.allclose(area, [2, 2, 1.25**2 / 2])
    assert np.allclose(n, [0, 0, 1])
    ids, z = topdown(s, p, 4)
    assert ids[0, 0] == 2 and np.isclose(z[0, 0], 1)
    assert ids[1, 2] == -1 and np.isnan(z[1, 2])
    c = coverage(ids, z, mask, edge, grid)
    assert c["area_m2"] == 6 and c["hit_m2"] == 4 and c["missed_m2"] == 2
    assert c["largest_gap_m2"] == 2 and c["gap_components"] == 1
    assert c["height_m"]["n"] == 4 and c["longest_hit_edge_m"]["n"] == 4
    assert contains(
        np.array([[-0.1, 0], [3.0, 1], [2.9, 1.99]]), grid, mask
    ).tolist() == [False, False, True]


@isolated
def test_point_fidelity_applies_rigid_motion():
    grid = dict(x0=-1, y0=-1, step=1, nx=2, ny=2)
    mask = np.ones((2, 2), bool)
    s = scene(np.array([[-1.0, -1, 2], [1, -1, 2], [0, 2, 2]]), np.array([[0, 1, 2]]))
    mat = np.eye(4)
    mat[:3, 3] = [1, 2, 2]
    points = np.array(
        [[-1.0, -2, 0, 0, 0, 1], [-1, -2, 1, 0, 0, 1], [4, 0, 2, 0, 0, 1]]
    )
    r = residual(s, mat, points, grid, dict(E=mask, C=mask, outside=~mask))
    assert r["E_all"]["within_0p3m"] == 0.5
    assert r["E_horizontal"]["distance_m"]["p50"] == pytest.approx(0.5)
    assert "outside_all" not in r
    with pytest.raises(ValueError, match="degenerate"):
        face_stats(np.zeros((3, 3)), np.array([[0, 1, 2]]))
