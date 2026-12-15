from types import SimpleNamespace
import numpy as np
import pytest

from scratch.m3.rf.ground_proxy import build, corners, lower_limits, tile_mesh


def test_shared_vertices_single_layer_and_missing_neighbours():
    g = dict(nx=5, ny=5, x0=0.0, y0=0.0, step=0.5)
    z = np.full((5, 5), -108.0)
    z[1, 1] = np.nan
    p = corners(z)
    assert np.isnan(p[0, :]).all() and np.isnan(p[1:3, 1:3]).all()
    assert p[3, 3] == -108.0
    m = np.zeros_like(z, dtype=bool)
    m[3, 2:4] = True
    v, f = tile_mesh(p, m, g)
    assert v.shape == (6, 3) and f.shape == (4, 3)
    assert np.allclose(v.min(0), [1.0, 1.5, -108.0])
    assert np.allclose(
        np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])[:, 2], 0.25
    )
    m[1, 1] = True
    with pytest.raises(ValueError):
        tile_mesh(p, m, g)


def test_existing_road_below_crown_precludes_proxy():
    g = dict(nx=20, ny=20, x0=0.0, y0=0.0, step=1.0)
    v = np.array(
        [
            [-1.0, -1.0, 8.0],
            [40.0, -1.0, 9.0],
            [-1.0, 40.0, 8.0],
            [3.2, 3.2, 0.2],
            [4.2, 3.2, 0.4],
            [4.2, 3.7, 0.2],
        ]
    )
    f = np.arange(6).reshape(2, 3)
    one = np.ones((20, 20))
    proxy = dict(
        face=one.astype(int) * 0,
        terrain=one * 0.0,
        top=one * 8.0,
        nearest=one,
        spread=one * 0.1,
        observed_ground=one < 0,
    )
    proxy["observed_ground"][9, 10] = True
    opts = dict(
        min_clear_m=2.0,
        max_nearest_m=8.0,
        max_spread_m=0.7,
        max_step_m=0.4,
        separation_m=0.6,
        minimum_m2=0.5,
    )
    lo = lower_limits(v, f, g, np.ones_like(one, bool))
    assert np.isclose(lo[3, 3], 0.2) and lo[7, 7] == 8.0
    out, tri, mask, record = build(
        SimpleNamespace(v=v, f=f), g, proxy, np.array([True, False]), opts
    )
    assert not mask[3, 3] and not mask[3, 4] and not mask[9, 10]
    assert mask[7, 7] and record["min_separation_m"] == 8.0
    assert len(tri) == 2 * mask.sum() and np.all(out[:, 2] == 0)
    assert not build(
        SimpleNamespace(v=v, f=f), g, proxy, np.array([False, False]), opts
    )[2].any()
