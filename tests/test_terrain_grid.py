import json
from pathlib import Path
import numpy as np
import pytest
from scratch.m3.refine.terrain_grid import (
    ground_seeds,
    interpolate,
    locations,
    medians,
    subgrid,
    xy_of,
)


def params():
    return json.loads(
        (
            Path(__file__).resolve().parents[1] / "scratch/m3/refine/terrain.json"
        ).read_text()
    )


def test_low_only_real_ground_and_no_inferred_fill():
    ids = np.array([[0, 1, 2, 3], [4, 5, -1, 6]])
    labels = np.array([1, 2, 3, 4, 5, 6, 2])
    src = dict(
        label_id=labels,
        evidence_type=np.array([1, 1, 1, 2, 1, 1, 1]),
        local_ground_z=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )
    z = np.array([[0.0, 0.2, 0.3, 0.0], [0.15, 0.9, np.nan, 6.0]])
    keep = ground_seeds(z, np.ones_like(z), ids, src, params())
    assert np.flatnonzero(keep).tolist() == [1, 4]
    result = medians(z, keep, 2)
    assert result[0, 0] == pytest.approx(0.175) and np.isnan(result[0, 1])


def test_surrounding_plane_outlier_edge_and_distance():
    xy = np.array(
        [(i, j) for i in [-5.0, 0.0, 5.0] for j in [-5.0, 0.0, 5.0] if i or j]
    )
    heights = np.full(len(xy), -110.0)
    heights[0] += 30.0
    opts = params()
    p = np.array([[0.0, 0.0], [12.0, 5.0], [500.0, 500.0]])
    z, dist, dispersion, n = interpolate(xy, heights, p, opts)
    assert z[0] == pytest.approx(-110) and n[0] == 7 and dist[0] == 5
    assert dispersion[0] < 1e-4
    assert np.isnan(z[1:]).all()
    with pytest.raises(ValueError):
        interpolate(xy, heights[:-1], p, opts)


def test_fine_grid_edges_and_index_round_trip():
    g = subgrid(dict(x0=-1.0, y0=2.0, step=2.0, ny=2, nx=3), 4)
    ids = np.arange(g["nx"] * g["ny"])
    xy = xy_of(ids, g)
    y, x, ok = locations(xy, g)
    assert ok.all() and np.array_equal(y * g["nx"] + x, ids)
    assert not locations(np.array([[-1.01, 2.0], [5.0, 3.0]]), g)[2].any()
