import numpy as np
import pytest
from pathlib import Path
from scratch.m3.rf.solve import load_json
from scratch.m4.vehicle import fit_library as f

OPT = load_json(
    Path(__file__).resolve().parents[1] / "scratch/m4/vehicle/fit_library.json"
)


def test_scale_interval_rejects_wrong_vehicle_family():
    p = np.array([0.0, 0.0, 0.1, 4.5, 1.8, 1.5])
    assert f.scale_interval(p, np.array([10.0, 2.5, 3.5]), 1.5, OPT) is None
    lo, hi = f.scale_interval(p, np.array([4.6, 1.8, 1.45]), 1.5, OPT)
    assert lo < 1 < hi
    assert f.scale_interval(p, p[3:], 3.0, OPT) is None


def test_contacts_on_slope_and_non_uniform_manipulations():
    plane = dict(origin_xy=[10.0, 4.0], z_at_origin=-20, dz_dxy=[0.015, -0.04])
    mat = f.similarity(np.array([9.5, 5.0, 2.0, 1.05]), plane)
    car = dict(contacts=np.array([[1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0.0]]))
    assert f.check_pose(car, plane, mat) < 1.0e-9
    for factor in [0.0, 0.92, -1.0]:
        invalid = mat.copy()
        invalid[:3, 0] *= factor
        with pytest.raises(ValueError, match="similarity"):
            f.check_pose(car, plane, invalid)
    mat[2, 3] += 0.015
    with pytest.raises(ValueError, match="wheel"):
        f.check_pose(car, plane, mat)


def test_heading_flip_and_abstention():
    left = (1, np.array([0.3, 0.1, 0.3, 0.34]), True)
    right = (2, np.array([0.1, 0.18, 0.17, 0.18]), True)
    p, q = f.compare_headings(left, right, OPT)
    assert p == 2 and q["resolved"]
    assert not f.compare_headings(left, left, OPT)[1]["resolved"]
    assert not f.compare_headings((*left[:2], False), right, OPT)[1]["resolved"]


def test_projected_union_does_not_fill_space_between_instances():
    v = np.array([[1, 1], [6, 1], [6, 7], [1, 7]], float) + 0.5
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    yy, xx = np.mgrid[1:8, 1:7]
    data = dict(pos=np.c_[xx.ravel(), yy.ravel()], scale=np.ones(2))
    assert f.raster(v, faces, data) == 1.0
    assert (
        f.raster(
            np.vstack((v, v + np.array([15, 0]))), np.vstack((faces, faces + 4)), data
        )
        == 0.5
    )
