import json
import struct

import numpy as np
import pytest

from scratch.m3.qa import view_support as v

G = dict(nx=2, ny=2, x0=-1, y0=-1, step=1)
P = (np.eye(3), np.zeros(3), np.array([2, 2, 1, 1]), np.array([2, 2]))
IDENTITY = np.eye(4)
C = np.array([0, 0, 2.0])
D = (np.array([0, 1]), np.array([0, 1]))


def test_projection_center_and_behind():
    points = np.array(
        [[0, 0, -1.0], [0, 0, 0], [-1, -1, 2], [1, 0, 2], [0.99, 0.99, 2]]
    )
    uv, ok, _ = v.project(points, IDENTITY, P)
    assert ok.tolist() == [False, False, True, False, True]
    assert np.array_equal(uv[2], [0, 0])
    assert v.bounds(points[0], np.ones(3) * 0.2, IDENTITY, P) is None
    assert np.array_equal(
        v.bounds(points[1], np.ones(3) * 0.2, IDENTITY, P), [[0, 0], [2, 2]]
    )
    assert v.bounds(np.array([20.0, 20, 1]), np.ones(3) * 0.2, IDENTITY, P) is None


def test_invert_pose():
    m = IDENTITY.copy()
    m[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    m[:3, 3] = [101, 23, -90]
    p = (
        np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
        np.array([0.5, 0.5, 1]),
        P[2],
        P[3],
    )
    y = v.backproject(np.array([0, 1]), np.array([0, 1]), np.array([2.0, 2.0]), m, p)
    assert np.allclose(y, [[100, 22, -89], [100, 23, -90]])
    uv, ok, depth = v.project(y, m, p)
    assert ok.all() and (depth == 2).all()
    np.testing.assert_allclose(uv, [[0.5, 0.5], [1.5, 1.5]])


def test_footprint_no_clamped_pixels():
    x = np.array(
        [
            [-1.01, -1, 2],
            [-1, -1, 2],
            [0, 0, 2.5],
            [0.99, 0.99, 1.5],
            [1, 1, 2],
            [0.99, 0.99, 2.51],
            [-1, 0, 2],
        ]
    )
    assert v.support(x, G, v.lookup(G, D), 2, 0.5).tolist() == [0, 1, 1]


def test_split():
    assert v.split(["a", "b", "c"], "abc", ["a"], ["a", "b"])["additional"] == {"b"}
    for near, aug in [
        ([], ["a"]),
        (["a", "a"], ["a"]),
        (["a"], ["b"]),
        (["a"], ["a", "d"]),
        (["a"], ["a", "a"]),
    ]:
        with pytest.raises(ValueError):
            v.split(["a", "b"], "ab", near, aug)


def test_log_binding(tmp_path):
    f = tmp_path / "inventory.csv"
    info = tmp_path / "inventory.json"
    for items, empty in [("a\nb\n", []), ("a\nb\n", ["a"]), ("a\na\n", [])]:
        f.write_text("filename\n" + items)
        info.write_text(json.dumps(dict(count=2, sha256=v.digest(f), empty=empty)))
        if empty or "b" not in items:
            with pytest.raises(ValueError):
                v.inventory(tmp_path, ["a", "b"])
        else:
            assert len(v.inventory(tmp_path, ["b", "a"])) == 2
        f.write_text("filename\nb\na\n")
        with pytest.raises(ValueError):
            v.inventory(tmp_path, ["a", "b"])


def test_same_frame_not_counted_twice(tmp_path):
    rec = {"x": {}}
    for name, arr in [
        ("depth", np.array([2, 2, 2, 2])),
        ("normal", np.array([0] * 8 + [1, 0, 1, 1])),
    ]:
        f = tmp_path / "stereo" / (name + "_maps") / "x.geometric.bin"
        f.parent.mkdir(parents=True)
        f.write_bytes(f"2&2&{len(arr) // 4}&".encode() + arr.astype("<f4").tobytes())
        rec["x"][name + "_sha256"] = v.digest(f)
    grid = dict(nx=1, ny=1, x0=-1, y0=-1, step=2)
    data = v.views(
        [C], grid, 1, 0.5, IDENTITY, {"x": P}, {"train": {"x"}}, tmp_path, rec
    )[0]["train"]
    a = data["measured"]
    assert a["hits"]["maximum"] == 1 and a["frames"] == 1 and a["pixels"] == 3
    assert all(row["in_frame"] == 1 for row in data["planes"])
    f.write_bytes(f.read_bytes()[:-1] + b"\0")
    with pytest.raises(ValueError, match="changed depth"):
        v.views([C], grid, 1, 0.5, IDENTITY, {"x": P}, {"train": {"x"}}, tmp_path, rec)


def test_read_rectified_unknown_tracks(tmp_path):
    f = tmp_path / "sparse"
    f.mkdir()
    (f / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 4, 1, 2, 2, *P[2]))
    p = f / "images.bin"
    p.write_bytes(
        struct.pack("<QI7dI", 1, 1, 1, 0, 0, 0, 0, 0, 0, 4)
        + b"frame\0"
        + struct.pack("<Q2dq", 1, 0.5, 0.5, -1)
    )
    poses = v.read_poses(tmp_path)
    for x, t in zip(poses["frame"], P, strict=True):
        assert np.array_equal(x, t)
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError, match="truncated"):
        v.read_poses(tmp_path)
