import json
from pathlib import Path
import numpy as np
import pytest

from scratch.m3.refine.crown_units import bounds, profile, units

opt = json.loads(
    (
        Path(__file__).resolve().parents[1] / "scratch/m3/refine/crown_units.json"
    ).read_text()
)


def test_footprint_includes_cell_edges():
    xy = np.array([[i, j] for i in range(4) for j in range(3)]) * 0.5 + [350, -100]
    box = bounds(xy, 0.5)
    assert [box["length_m"], box["width_m"]] == pytest.approx([2, 1.5])
    assert [box["cx"], box["cy"]] == pytest.approx([350.75, -99.5])


def test_height_profile_does_not_fill_missing_brackets():
    h = np.array([4.2, 7, 3.5])
    span = np.array([1.7, np.nan, 0.75])
    data = profile(h, span, 1, 0.25)
    assert sum(data) == pytest.approx(2.45 * 0.25)
    assert data[:2] == [0.0, 0.0] and data[4] == pytest.approx(0.05)
    assert profile(h, np.full(3, np.nan), 1, 0.25) == []
    with pytest.raises(ValueError):
        profile(h, np.array([20, 1, 1]), 1, 0.25)


def test_group_separation_and_unobserved_gaps():
    y, x = np.indices((13, 35))
    h = (
        5
        + 5 * np.exp(-((x - 7) ** 2 + (y - 6) ** 2) / 12)
        + 5 * np.exp(-((x - 20) ** 2 + (y - 6) ** 2) / 12)
    )
    mask = x < 28
    mask[3:5, 6:9] = False
    mask[8:10, 32:34] = True
    flat = np.flatnonzero(mask)
    labels, components, info = units(
        dict(ny=13, nx=35, step=0.5), flat, h.ravel()[flat], opt
    )
    assert len(labels) == len(flat)
    assert (labels == 0).sum() == 4
    assert len(set(components)) == 2
    assert len(info) == 3 and info[1]["kind"] == "cluster_part"
    assert np.min(np.bincount(labels)[1:]) >= 14
    with pytest.raises(ValueError):
        units(dict(ny=13, nx=35, step=0.5), flat[::-1], h.ravel()[flat], opt)
