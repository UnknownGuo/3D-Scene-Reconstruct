from pathlib import Path
import json
import numpy as np
import pytest
from scratch.m4.building import facade as fa

OPT = json.loads(Path(fa.__file__).with_suffix(".json").read_text())
FRAME = {"rotation": np.eye(3).tolist()}


def camera(gi, dx, z=5.0):
    return (
        gi,
        "test.jpg",
        np.array([dx, 0.0, z]),
        np.diag([1.0, -1.0, -1.0]),
        np.array([[8.0, 0.0, 12.0], [0.0, 8.0, 10.0], [0.0, 0.0, 1.0]]),
        np.zeros(4),
        np.array([24, 20]),
    )


def test_side_frame_and_cell_centres():
    for k in range(4):
        a = fa.axes(k, FRAME)
        np.testing.assert_array_equal(np.cross(a[0], a[1]), a[2])
        np.testing.assert_array_equal(-a[2], fa.axes((k + 2) % 4, FRAME)[2])
        meta = dict(top=20, left=10, step=0.25, plane=6, axis=a)
        coords = fa.backproject(
            meta, np.array([0, 1]), np.array([2, 3]), np.array([6.0, 7.0])
        )
        np.testing.assert_allclose(
            coords @ a.T, [[10.625, 19.875, 0.0], [10.875, 19.625, -1.0]]
        )
    with pytest.raises(ValueError):
        fa.axes(0, {"rotation": np.diag([1.0, 1.0, -1.0])})
    with pytest.raises(ValueError):
        fa.axes(-1, FRAME)


def test_projected_samples_obstructions_and_sectors(monkeypatch):
    # One unobserved foreground and one fully occluded hit, plus one visible point
    grid = dict(face=np.array([[9, 11, -1]]))
    p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    n = np.tile([0.0, 0.0, 1.0], (2, 1))
    cams = {i: camera(i, x) for i, x in enumerate([-3.0, 0.0, 3.0])}
    cams[8] = camera(8, 0.0, z=-5.0)
    imgs = {
        i: np.stack([y, x, np.full((10, 12), i)], axis=2).astype("u1")
        for i in cams
        for y, x in [np.indices((10, 12))]
    }

    def cast(rt, rays):
        assert (rays[:, 2] > 0).all()
        return np.array([9, 12]), np.ones(len(rays))

    monkeypatch.setattr(fa.holdout, "cast", cast)
    records = fa.color(grid, p, n, np.eye(3), None, cams, imgs.__getitem__, OPT)
    assert {x["gi"] for x in records} == {0, 1, 2}
    np.testing.assert_array_equal(grid["gi"], [[1, -1, -1]])
    np.testing.assert_array_equal(grid["bgr"][0, 0], [5, 6, 1])
    np.testing.assert_array_equal(grid["sector_gi"][0, 0], [-1, 0, 1, 2, -1])
    np.testing.assert_array_equal(grid["views"], [[3, 0, 0]])
    assert (grid["bgr"][0, 1:] == 0).all()


def test_raster_parent_mesh_id_and_area_budget(monkeypatch):
    src = dict(
        v=np.array([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]),
        f=np.array([[0, 1, 2]]),
        body=np.array([True]),
        fid=np.array([437]),
        facade=np.array([True]),
    )

    def cast(rt, rays):
        return np.array([437, 811, -1, -1]), np.array([1.0, 1.0, np.inf, np.inf])

    monkeypatch.setattr(fa.holdout, "cast", cast)
    opt = dict(OPT, step_m=1.0, padding_m=0.0, stand_off_m=1.0, max_pixels=4)
    data, q, n, base, record = fa.raster(0, FRAME, src, None, opt)
    np.testing.assert_array_equal(data["face"], [[437, -1], [-1, -1]])
    assert data["candidate"].sum() == 1 and np.isfinite(data["depth"]).sum() == 1
    np.testing.assert_allclose(q, [[0.0, 0.5, 1.5]])
    np.testing.assert_allclose(n, [[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        fa.raster(0, FRAME, src, None, dict(opt, max_pixels=3))
