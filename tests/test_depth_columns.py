import numpy as np
import pytest

from scratch.m3.qa import depth_columns as dc

GD = dict(nx=2, ny=2, x0=-1, y0=-1, step=1.0)
P = (np.eye(3), np.zeros(3), np.array([2, 2, 1, 1]), np.array([2, 2]))


def test_mark_boundaries():
    m = np.zeros((2, 2), bool)
    xyz = np.array(
        [
            [-1, -1, 2],
            [-1, -1, 2],
            [-1, 0, 3],
            [1, 0, 3],
            [-1.01, 0, 2],
            [0, 1, 2],
            [0, -1, 1.99],
            [0, 0, 3.01],
        ]
    )
    assert dc.mark(m, GD, [2, 3], xyz) == 3
    assert m.tolist() == [[True, False], [True, False]]


def test_one_frame_counts_rows_and_distinct_cells():
    m = np.ones((2, 2), bool)
    d = np.full((2, 2), 2, dtype=np.float32)
    n = np.zeros((3, 2, 2), dtype=np.float32)
    n[2] = [[1, 0], [1, 1]]
    d[1, 1] = 0
    for stripe in [1, 2, 128]:
        assert dc.one_frame(m, GD, [1, 3], np.eye(4), P, d, n, stripe) == (2, 2)
        assert m.tolist() == [[True, False], [True, False]]
    d[1, 1] = 4
    assert dc.one_frame(m, GD, [1, 3], np.eye(4), P, d, n) == (3, 2)
    assert m.sum() == 2
    shift = np.eye(4)
    shift[0, 3] = 0.5
    grid = dict(GD, x0=0, y0=-2, step=4)
    assert dc.one_frame(m, grid, [1, 3], shift, P, d, n, stripe=1) == (3, 2)
    assert m.sum() == 1
    with pytest.raises(ValueError):
        dc.one_frame(m, grid, [1, 3], shift, P, d, n[:, 1:])
    n[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        dc.one_frame(m, grid, [1, 3], shift, P, d, n)


def test_summary_has_nonsemantic_and_noncrop_denominators():
    x = np.array([[0, 2, 3], [99, 4, 6]])
    k = np.array([[1, 3, 5], [0, 7, 2]])
    z = dc.tally(x, k, 0.25, 3)
    assert z["E"]["total"] == 1 and z["E"]["none"] == 0.25
    assert z["EC"]["few"] == 0.25 and z["EC"]["multiple"] == 0.25
    assert z["outside"]["none"] == 0.25
    assert z["geometry_only"]["total"] == 0.5
    assert z["E"]["views"]["n"] == 4
    assert dc.tally(x, k * 0, 0.25, 3)["EC"]["views"] == {"n": 0}


def test_header_and_binding(tmp_path):
    for name, arr in [("depth", [2, 2, 2, 2]), ("normal", [0] * 8 + [1] * 4)]:
        f = tmp_path / "stereo" / (name + "_maps") / "a.geometric.bin"
        f.parent.mkdir(parents=True)
        f.write_bytes(
            f"2&2&{len(arr) // 4}&".encode() + np.asarray(arr, dtype="<f4").tobytes()
        )
    rec = dc.dense.inspect_pair(tmp_path, "a")
    d, n = dc.maps(tmp_path, "a", P, rec)
    assert dc.good(d, n).all()
    del d, n
    for k, v in [("normal_sha256", "other"), ("depth_sha256", "other"), ("width", 3)]:
        with pytest.raises(ValueError):
            dc.maps(tmp_path, "a", P, {**rec, k: v})


def test_invalid_options():
    p = dict(subcells=4, min_views=3, z_limits_m=[-50, 20])
    assert dc.options(p) == [-50, 20]
    for x in [
        dict(min_views=True),
        dict(subcells=17),
        dict(z_limits_m=[0, 0]),
        dict(z_limits_m=[-1, float("nan")]),
    ]:
        with pytest.raises(ValueError):
            dc.options(dict(p, **x))
