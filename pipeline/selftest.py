#!/usr/bin/env python3
"""Pipeline self-test: adjacency / undistort / normal gate / attribute contract."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate3_vote as v  # noqa: E402


def test_adjacency():
    F = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    adj = v.face_adjacency_lean(F)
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
    print("PASS undistort center", center, "corner_shift",
          float(np.linalg.norm(corner[:2] - pinhole)))


def test_normal_gate():
    nz = np.array([1.0, 0.0, -1.0])
    roof = v.normal_ok("hard_ground", nz)
    whole = v.normal_ok("building", nz)
    assert roof.tolist() == [True, False, True], roof
    assert whole.tolist() == [True, True, True], whole
    old = v.VERT_CLASSES
    try:
        v.VERT_CLASSES = {"building_facade_concrete"}
        wall = v.normal_ok("building_facade_concrete", nz)
        assert wall.tolist() == [False, True, False], wall
    finally:
        v.VERT_CLASSES = old
    print("PASS normal_gate", roof.tolist(), whole.tolist())


def test_attributes(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"required attributes artifact missing: {path}")
    z = np.load(path)
    need = ["label_id", "confidence", "visible_view_count", "valid_view_count",
            "class_view_count", "evidence_type", "smoothed", "weight_best",
            "propagated_weight", "classes", "vocab_sha256", "face_count"]
    for k in need:
        assert k in z.files, k
    n = int(z["face_count"][0])
    for k in ("label_id", "confidence", "visible_view_count", "valid_view_count",
              "class_view_count", "evidence_type", "smoothed", "weight_best",
              "propagated_weight"):
        assert len(z[k]) == n, (k, len(z[k]), n)
    lab = z["label_id"]
    vis = z["visible_view_count"].astype(np.int64)
    if "geometry_view_count" in z or "matched_view_count" in z:
        geo, matched = z["geometry_view_count"], z["matched_view_count"]
        assert geo.shape == (n,) and geo.dtype == np.uint16
        assert matched.shape == (1,) and matched.dtype.kind in "iu"
        assert 0 < int(matched[0]) <= np.iinfo(np.uint16).max
        assert np.all((vis <= geo) & (geo <= matched[0])), "inconsistent first-hit counts"
    val = z["valid_view_count"].astype(np.int64)
    cls = z["class_view_count"].astype(np.int64)
    w = z["weight_best"].astype(np.float64)
    evi = z["evidence_type"]
    assert int(((evi == 0) & (lab > 0)).sum()) == 0, "colored unknown"
    assert int((cls > val).sum()) == 0, "class support exceeds valid frames"
    assert int((val > vis).sum()) == 0, "valid frames exceed visible frames"
    # Recompute observed eligibility from raw columns; a stored observed face
    # that fails the rule is a regression, not a threshold preference.
    should = (val >= v.OBS_MIN_VIEWS) & (cls >= v.OBS_MIN_CLASS_VIEWS) & (w > 0)
    bad = (evi == 1) & (~should)
    assert int(bad.sum()) == 0, f"{int(bad.sum())} observed faces fail the raw rule"
    if int((evi > 0).sum()) == 0:
        raise AssertionError("all faces unknown; refusing to accept an empty result")
    print("PASS attributes", path, "faces", n,
          "observed", int((evi == 1).sum()), "inferred", int((evi == 2).sum()))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("FAIL attributes: pass the current run's attributes NPZ as the only argument")
        raise SystemExit(2)
    test_adjacency()
    test_undistort()
    test_normal_gate()
    test_attributes(sys.argv[1])
    print("ALL_PASS")
