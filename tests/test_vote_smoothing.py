#!/usr/bin/env python3
"""T12 regression: deterministic smoothing, observed protection, propagation."""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import vote_ops  # noqa: E402


def _star(weights, labels=None, evi=None):
    n = len(weights)
    lab = np.array(labels if labels is not None else [1] + [2] * (n - 1), np.uint8)
    ev = np.array(evi if evi is not None else [2] * n, np.uint8)
    conf = np.array([0.9] * n, np.float32)
    fn = np.tile(np.array([0, 0, 1], np.float32), (n, 1))
    adj = np.array([[0, i] for i in range(1, n)], np.int64)
    return lab, np.array(weights, np.float32), ev, conf, adj, fn


def test_star_and_order():
    lab, w, ev, conf, adj, fn = _star([1, 10, 5, 20])
    l1, e1, c1, sm1, cnt1, flips1, pw1 = vote_ops.smooth_faces(
        lab, w, ev, conf, adj, fn, class_cnt=np.zeros(4, np.uint16), rounds=1)
    assert l1[0] == 2 and e1[0] == 2 and sm1[0] == 1, (l1, e1, sm1)
    assert abs(c1[0] - 0.45) < 1e-6 and abs(pw1[0] - 10.0) < 1e-6, (c1, pw1)
    assert flips1[0] == 1
    l2, e2, c2, sm2, _, flips2, pw2 = vote_ops.smooth_faces(
        lab, w, ev, conf, adj[::-1], fn, class_cnt=np.zeros(4, np.uint16), rounds=1)
    assert np.array_equal(l1, l2) and np.array_equal(e1, e2)
    assert abs(c1[0] - c2[0]) < 1e-6 and abs(pw1[0] - pw2[0]) < 1e-6
    print("PASS star_order", l1[0], c1[0], pw1[0])


def test_observed_and_weak_source():
    lab, w, ev, conf, adj, fn = _star([1, 100])
    ev[0] = 1
    l, e, c, sm, cnt, flips, pw = vote_ops.smooth_faces(
        lab, w, ev, conf, adj, fn, rounds=2)
    assert l[0] == 1 and e[0] == 1 and sm[0] == 0
    # target stronger than source: no flip
    lab, w, ev, conf, adj, fn = _star([10, 5])
    l, e, c, sm, cnt, flips, pw = vote_ops.smooth_faces(
        lab, w, ev, conf, adj, fn, rounds=2)
    assert l[0] == 1 and sm[0] == 0
    print("PASS observed_weak")


def test_chain_two_rounds():
    lab = np.array([1, 2, 2], np.uint8)
    w = np.array([10, 5, 1], np.float32)
    ev = np.array([1, 2, 2], np.uint8)  # root is observed, not movable
    conf = np.array([0.9, 0.9, 0.9], np.float32)
    fn = np.tile(np.array([0, 0, 1], np.float32), (3, 1))
    adj = np.array([[0, 1], [1, 2]], np.int64)
    l, e, c, sm, cnt, flips, pw = vote_ops.smooth_faces(
        lab, w, ev, conf, adj, fn, rounds=2)
    assert l.tolist() == [1, 1, 1], l.tolist()
    assert e.tolist() == [1, 2, 2], e.tolist()
    assert flips[0] == 1 and flips[1] == 1, flips
    assert np.all(np.diff([0.9, c[1], c[2]]) <= 1e-6)
    print("PASS chain_two_rounds", flips, l.tolist())


def test_tie_break_lower_id():
    # target 0 has two equal strongest neighbors 1 and 2; choose 1
    lab = np.array([3, 1, 2], np.uint8)
    w = np.array([1, 10, 10], np.float32)
    ev = np.array([2, 2, 2], np.uint8)
    conf = np.ones(3, np.float32)
    fn = np.tile(np.array([0, 0, 1], np.float32), (3, 1))
    adj = np.array([[0, 2], [0, 1]], np.int64)  # deliberately reversed
    l, *_ = vote_ops.smooth_faces(lab, w, ev, conf, adj, fn, rounds=1)
    assert l[0] == 1, l.tolist()
    print("PASS tie_break", l.tolist())


if __name__ == "__main__":
    test_star_and_order()
    test_observed_and_weak_source()
    test_chain_two_rounds()
    test_tie_break_lower_id()
    print("ALL_PASS")
