import numpy as np
import pytest
from scratch.m3.qa.surface_audit import footprint, group, tally, region_codes


def test_xy_and_unknown_denominators():
    g = dict(x0=1, y0=2, nx=3, ny=1, step=2)
    m = {
        "C": np.array([[True, False, True]]),
        "E": np.array([[True, True, False]]),
        "semantic": np.array([[True, False, False]]),
    }
    z = region_codes(g, m, g)
    assert z.tolist() == [[7, 1, 2]]
    survey = dict(face=np.array([[-1, 0, 1]]))
    a = dict(label_id=np.array([0, 4]), evidence_type=np.array([0, 2]))
    metrics = group(footprint(z, survey, a) * 4.0)
    assert metrics["E"]["total"] == metrics["C"]["total"] == 8.0
    assert metrics["E"]["unknown"] == metrics["E"]["missing"] == 4.0
    assert metrics["C"]["unknown"] == 0.0 and metrics["C"]["inferred"] == 4.0
    assert metrics["outside"]["unknown"] == 4.0 and metrics["outside"]["missing"] == 0.0
    assert metrics["semantic"]["hit"] == 0.0
    with pytest.raises(ValueError):
        region_codes(g, m, dict(g, x0=3))
    with pytest.raises(ValueError):
        region_codes(g, dict(m, semantic=m["C"]), g)


def test_area_and_counts_and_rigid_label_rules():
    z = np.array([5, 3, 1])
    y = np.array([0, 7, 1])
    ev = np.array([0, 1, 2])
    arr = tally(z, y, ev, np.array([1.0, 2.0, 4.0]))
    assert group(arr)["E"]["classes"] == [1.0, 4.0, 0, 0, 0, 0, 0, 2.0]
    assert group(tally(z, y, ev))["E"]["total"] == 3
    for bad in [np.array([0, 0, 2]), np.array([1, 1, 2]), np.array([0, 1, 3])]:
        with pytest.raises(ValueError):
            tally(z, y, bad)
