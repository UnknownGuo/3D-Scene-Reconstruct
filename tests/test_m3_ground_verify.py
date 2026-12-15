import numpy as np
import pytest
from scratch.m3.qa import ground_verify as check


def test_original_ids_and_exact_source_evidence_required():
    ids = np.array([0, 2])
    base = np.array([5, 0, 5])
    ev = np.array([1, 0, 2])
    d = dict(
        source_face=ids,
        old=base[ids],
        old_evidence=ev[ids],
        label=np.array([2, 2]),
        evidence=np.array([2, 2]),
    )
    assert np.array_equal(check.validate_arrays(d, base, ev), ids)
    for name, bad in [
        ("source_face", [0, 1]),
        ("source_face", [2, 0]),
        ("source_face", [2, 2]),
        ("old", [2, 5]),
        ("label", [2, 0]),
        ("old_evidence", [2, 2]),
        ("evidence", [1, 2]),
    ]:
        with pytest.raises(ValueError):
            check.validate_arrays({**d, name: np.array(bad)}, base, ev)
    with pytest.raises(ValueError):
        check.validate_arrays(dict(d, bad=ids), base, ev)


def test_intersections_catch_tiny_positive_area_and_reject_height_excursion():
    xyz = np.array([[[0.0, 0.0, 0.1], [1.0, 0.0, 0.2], [0.5, 1.0, 0.1]]])
    m = np.zeros((2, 2), bool)
    m[0, 0] = True
    g = dict(step=1.0, x0=0.0, y0=0.0)
    z = np.zeros((2, 2))
    r = check.intersections(xyz, g, m, z, 0.6)
    assert r["sum_m2"] == 0.5 and r["outside"] == 0 and r["positive_area"] == 1
    xyz[0, 1, 0] += 1.0e-4
    with pytest.raises(ValueError):
        check.intersections(xyz, g, m, z, 0.6)
    m[0, 1] = True
    assert check.intersections(xyz, g, m, z, 0.6)["positive_area"] == 2
    z[0, 1] = 1.1
    with pytest.raises(ValueError):
        check.intersections(xyz, g, m, z, 0.6)
