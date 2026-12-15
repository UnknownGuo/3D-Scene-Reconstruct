"""Evaluation cannot access train data or unlock test after a candidate change."""

import json
import cv2
import numpy as np
import pytest
from scratch.m3.qa.heldout_views import check_lock, check_rows, digest, spatial_indices
from scratch.m3.qa.heldout_pairs import index, match, pairs, verified


def test_crosssplit_and_pose_identity():
    x = dict(
        filename="a.jpg",
        flight="s",
        relative_path="s/a.jpg",
        region="A",
        global_index="105",
        split="val",
    )
    meta = dict(frames={"a.jpg": {"global_index": 105, "split": "val"}})
    check_rows([x], meta, "val", 1)
    for bad in [
        dict(global_index="115"),
        dict(relative_path="s/../a.jpg"),
        dict(split="train"),
    ]:
        with pytest.raises(ValueError):
            check_rows([{**x, **bad}], meta, "val", 1)
    with pytest.raises(ValueError):
        check_rows([x, x], meta, "val", 2)
    with pytest.raises(ValueError):
        check_rows([x], meta, "test", 1)


def test_lock_requires_frozen_input_bytes(tmp_path):
    with pytest.raises(ValueError):
        check_lock(None, None)
    source = tmp_path / "run.json"
    source.write_text("x")
    p = tmp_path / "lock.json"
    p.write_text(
        json.dumps(
            {
                "phase": "frozen_before_test",
                "inputs": {str(source): digest(source)},
                "candidates": ["coarse"],
            }
        )
    )
    sha = digest(p)
    assert check_lock(p, sha) == sha
    source.write_text("y")
    with pytest.raises(ValueError, match="changed"):
        check_lock(p, sha)
    p.write_text("{}")
    with pytest.raises(ValueError, match="frozen"):
        check_lock(p, sha)


def test_spatial_coverage_removes_duplicate_orientations():
    xy = np.array([[0.0, 0.0], [0.3, 0.3], [2.0, 1.0], [8.0, 8.0], [9.0, 8.0]])
    pick = spatial_indices(
        xy, np.array([2.0, 4.0, 5.0, 1.0, 0.5]), np.array([10, 10]), 3, bins=2
    )
    assert pick.tolist() == [2, 3, 1]


def test_pair_cheirality_parallax_and_reprojection():
    xyz = np.array(
        [
            [0.0, 0.0, 10.0],
            [1.0, 0.5, 6.0],
            [0.0, 0.0, 500.0],
            [0.0, 0.0, -10.0],
            [1.5, 0.5, 20.0],
        ]
    )

    def make(x):
        c = np.array([x, 0.0, 0.0])
        rays = xyz - c
        k = np.diag([1024.0, 1024.0, 1.0])
        k[:2, 2] = [800, 500]
        pts = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), k, None)[0][:, 0]
        return dict(
            uv=pts,
            ray=rays / np.linalg.norm(rays, axis=1, keepdims=True),
            K=k,
            D=np.zeros(4),
            center=c,
            rotation=np.eye(3),
            wh=np.array([1600, 1000]),
        )

    v1, v2 = make(-1.0), make(1.0)
    v2["uv"][-1, 1] += 10
    cand = np.column_stack([np.arange(len(xyz))] * 2)
    assert verified(v1, v2, cand, 5.0, 4.0).tolist() == [[0, 0], [1, 1]]
    assert len(verified(v1, v1, cand, 5.0, 4.0)) == 0
    # Look downwards for the planner's ground probes.
    for v in (v1, v2):
        v["rotation"] = np.diag([1.0, -1.0, -1.0])
    assert pairs({5: v1, 15: v2}, [-10.0], 3) == [(5, 15)]


def test_mutual_descriptor_matches():
    x = np.random.default_rng(66).uniform(size=(32, 128)).astype("f")
    indices = match(index(x, 5), index(x[::-1].copy(), 15), 0.8)
    assert len(indices) == 32
    assert np.all(indices.sum(1) == 31)
