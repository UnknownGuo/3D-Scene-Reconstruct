#!/usr/bin/env python3
"""T10 regression: frame-normalized weights and evidence counting."""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import vote_ops  # noqa: E402


def test_near_vs_far_weight():
    nf, ncls = 1, 2
    # 1 near frame: 500 pixels on face 0, mean weight 0.941
    add, pix, _ = vote_ops.aggregate_frame(
        np.zeros(500, np.int64), np.ones(500, np.int64),
        np.full(500, 0.941), nf, ncls)
    add_near = add.copy()
    assert pix[0] == 500
    assert abs(add[0, 1] - 0.941) < 1e-9, add[0, 1]
    # 9 far frames: 5 pixels each, mean weight 0.138 -> 1.242 total
    W = np.zeros((nf, ncls + 1), np.float64)
    for _ in range(9):
        add, _, _ = vote_ops.aggregate_frame(
            np.zeros(5, np.int64), np.ones(5, np.int64),
            np.full(5, 0.138), nf, ncls)
        W += add
    assert abs(W[0, 1] - 1.242) < 1e-9, W[0, 1]
    # Duplicating pixels within one frame must not change the mean.
    add2, _, _ = vote_ops.aggregate_frame(
        np.zeros(1000, np.int64), np.ones(1000, np.int64),
        np.full(1000, 0.941), nf, ncls)
    assert abs(add2[0, 1] - add_near[0, 1]) < 1e-9
    print("PASS near_far", round(add[0, 1], 3), round(W[0, 1], 3))


def test_class_split_and_empty():
    nf, ncls = 1, 2
    fids = np.array([0, 0, 0, 0], np.int64)
    labs = np.array([1, 1, 2, 2], np.int64)
    w = np.ones(4) * 0.5
    add, pix, _ = vote_ops.aggregate_frame(fids, labs, w, nf, ncls)
    assert pix[0] == 4
    assert abs(add[0, 1] - 0.25) < 1e-9 and abs(add[0, 2] - 0.25) < 1e-9
    add0, pix0, _ = vote_ops.aggregate_frame(np.array([], np.int64),
                                             np.array([], np.int64),
                                             np.array([]), nf, ncls)
    assert add0.sum() == 0 and pix0[0] == 0
    print("PASS class_split")


def test_evidence_thresholds():
    v = np.array([5, 3, 3, 3, 0, 3], np.uint16)
    c = np.array([3, 1, 2, 2, 0, 2], np.uint16)
    w = np.array([1, 1, 1, 0, 1, 1], np.float32)
    e = vote_ops.classify_evidence(v, c, w, 3, 2)
    assert e.tolist() == [1, 2, 1, 0, 0, 1], e.tolist()
    print("PASS evidence", e.tolist())


if __name__ == "__main__":
    test_near_vs_far_weight()
    test_class_split_and_empty()
    test_evidence_thresholds()
    print("ALL_PASS")
