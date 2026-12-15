import numpy as np
import pytest
from scratch.m3.qa import patch_extent as ext


def test_projection_is_not_surface_area_or_selected_cell_area():
    tri = np.array([[[0, 0, 0], [0.3, 0, 0], [0, 0.4, 0.3]]])
    p, s = ext.triangles(tri)
    assert np.allclose(p, 0.06) and np.allclose(s, 0.075)
    assert np.array_equal(ext.triangles(tri[:, ::-1])[0], p)
    for bad in [tri[0], tri * np.nan, tri * 0]:
        with pytest.raises(ValueError):
            ext.triangles(bad)


def test_even_subcells_skip_selection_ray_and_keep_all_neighbours():
    grid = dict(x0=-0.25, y0=0.0, nx=4, ny=6, step=0.5)
    tri = np.array([[[0.0, 0.1, 0], [0.3, 0.6, 0], [0.1, 0.05, 0]]])
    assert ext.bounds(tri, grid).tolist() == [0, 1, 4, 5]
    with pytest.raises(ValueError):
        ext.bounds(tri - 2, grid)
    for n in [1, 3, 0, 2.0]:
        with pytest.raises(ValueError):
            ext.subpoints(n)
    a = ext.subpoints(8)
    assert (
        len(np.unique(a, axis=0)) == 64 and not np.any(a == 0) and np.all(abs(a) < 0.5)
    )


def test_visible_area_casts_against_all_faces_and_keeps_holes(monkeypatch):
    grid = dict(x0=0.0, y0=0.0, nx=2, ny=1, step=1.0)
    pts = np.array([[0.1, 0.1, 0], [1.1, 0.2, 0], [0.3, 0.9, 0]])
    faces = np.array([[0, 1, 2], [0, 2, 1]])

    def cast(rt, xy, z):
        return np.where(xy[:, 0] >= 1, -1, np.where(xy[:, 0] > 0.5, 1, 0)), None

    monkeypatch.setattr(ext.geo, "topdown", cast)
    args = [
        None,
        3.0,
        grid,
        dict(face=np.array([[0, -1]])),
        np.array([[3, 1]]),
        pts,
        faces,
    ]
    res = ext.measure(*args, np.array([0]), (4,))
    assert res["centres"]["E"] == 1 and res["levels"]["4"]["visible"]["EC"] == 0.5
    assert res["levels"]["4"]["visible"]["outside"] == 0
    for ids in [np.array([0, 0]), np.array([], int), np.array([2]), np.array([-1])]:
        with pytest.raises(ValueError):
            ext.measure(*args, ids)
    args[3]["face"][0, 0] = -1
    with pytest.raises(ValueError):
        ext.measure(*args, np.array([0]))


def test_cannot_change_existing_objects_or_evidence():
    data = {
        k: np.zeros(4, int)
        for k in (
            "label_id",
            "building_instance_id",
            "vehicle_candidate_id",
            "evidence_type",
        )
    }
    ext.check_sources(data, np.array([1]), 0)
    for k in data:
        data[k][1] = 1
        with pytest.raises(ValueError):
            ext.check_sources(data, np.array([1]), 0)
        data[k][1] = 0
