#!/usr/bin/env python3
"""Pipeline self-test: adjacency / undistort / normal gate / attributes."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate3_vote as v  # noqa: E402


def test_adjacency():
    F = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    adj = v.face_adjacency_lean(F)
    # 无向边按端点规范化后比较；生产实现允许返回 (b,a)。
    norm = np.sort(adj, axis=1).tolist()
    assert norm == [[0, 1]], adj
    print("PASS adjacency", adj.tolist(), "normalized", norm)


def test_undistort():
    K = [1000., 1000., 512., 341., -0.039, -0.026, 0.0011, 0.00055]
    d = v.ray_dirs(K, K[4:8], 1024, 682, 1.0)
    center = d[341, 512]
    corner = d[0, 0]
    pinhole = np.array([(0.5 - 512) / 1000, (0.5 - 341) / 1000])
    assert abs(center[0]) < 1e-3 and abs(center[1]) < 1e-3
    assert np.linalg.norm(corner[:2] - pinhole) > 1e-3
    print("PASS undistort center", center, "corner_shift", float(np.linalg.norm(corner[:2] - pinhole)))


def test_normal_gate():
    nz = np.array([1.0, 0.0, -1.0])
    roof = v.normal_ok("rooftop_structures", nz)
    wall = v.normal_ok("building_facade_concrete", nz)
    assert roof.tolist() == [True, False, True], roof
    assert wall.tolist() == [False, True, False], wall
    print("PASS normal_gate", roof.tolist(), wall.tolist())


def test_attributes(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"required attributes artifact missing: {path}")
    z = np.load(path)
    need = ["label_id", "confidence", "visible_view_count", "class_view_count",
            "evidence_type", "smoothed", "weight_best", "face_count"]
    for k in need:
        assert k in z.files, k
    n = int(z["face_count"][0])
    assert len(z["label_id"]) == n
    assert int(((z["evidence_type"] == 0) & (z["label_id"] > 0)).sum()) == 0
    print("PASS attributes", path, "faces", n)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("FAIL attributes: pass ATTR_PATH to the current run artifact")
        raise SystemExit(2)
    test_adjacency()
    test_undistort()
    test_normal_gate()
    test_attributes(sys.argv[1])
    print("ALL_PASS")
