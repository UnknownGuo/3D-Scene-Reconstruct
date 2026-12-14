#!/usr/bin/env python3
"""R09: a relabelled face spreads its decayed weight, never the old direct weight."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
import vote_ops  # noqa: E402


def _chain(weights):
    lab = np.array([1, 2, 2], np.uint8)
    ev = np.array([1, 2, 2], np.uint8)  # root observed and immovable
    conf = np.full(3, 0.9, np.float32)
    fn = np.tile(np.array([0, 0, 1], np.float32), (3, 1))
    adj = np.array([[0, 1], [1, 2]], np.int64)
    return lab, np.array(weights, np.float32), ev, conf, adj, fn


def test_weak_middle_cannot_be_flipped_back():
    # [10, 1, 2]: middle inherits label 1 with propagation weight 5; the
    # weight-2 neighbour must not flip it back in round 2.
    lab, w, ev, conf, adj, fn = _chain([10, 1, 2])
    l, e, c, sm, cnt, flips, pw = vote_ops.smooth_faces(
        lab, w, ev, conf, adj, fn, class_cnt=np.array([5, 0, 0], np.uint16), rounds=2)
    # The middle keeps label 1 (the weight-2 neighbour cannot flip it back);
    # the third face may then inherit label 1 from the middle in round 2.
    assert l.tolist() == [1, 1, 1], l.tolist()
    assert abs(float(pw[1]) - 5.0) < 1e-6, pw
    assert flips == [1, 1], flips
    print("PASS decay_chain_10_1_2", l.tolist(), flips, pw.tolist())



def test_relabelled_face_does_not_lend_direct_weight():
    # [10, 9, 8]: middle gets label 1 with propagation weight 5.  In round 2 it
    # must not use the old direct weight 9 to beat the weight-8 neighbour.
    lab, w, ev, conf, adj, fn = _chain([10, 9, 8])
    l, e, c, sm, cnt, flips, pw = vote_ops.smooth_faces(
        lab, w, ev, conf, adj, fn, class_cnt=np.array([5, 0, 0], np.uint16), rounds=2)
    # Round 1: middle -> label 1 with propagation weight 5.  Round 2 must not
    # let the middle use its old direct weight 9 to convert the weight-8 face.
    assert flips[0] == 1, flips
    assert pw[2] == 0.0, "third face inherited label 1 through stale weight 9"
    # With symmetric weights the stronger weight-8 face may flip the weakened
    # middle back; the defect under test is the stale-weight propagation.
    assert l.tolist() in ([1, 1, 2], [1, 2, 2]), l.tolist()
    print("PASS decay_chain_10_9_8", l.tolist(), flips, pw.tolist())


def test_observed_never_moves():
    lab = np.array([1, 2], np.uint8)
    w = np.array([1.0, 10.0], np.float32)
    ev = np.array([1, 2], np.uint8)
    conf = np.ones(2, np.float32)
    fn = np.tile(np.array([0, 0, 1], np.float32), (2, 1))
    adj = np.array([[0, 1]], np.int64)
    l, e, c, sm, *_ = vote_ops.smooth_faces(lab, w, ev, conf, adj, fn, rounds=2)
    assert l[0] == 1 and e[0] == 1 and sm[0] == 0
    print("PASS observed_protected")


if __name__ == "__main__":
    test_weak_middle_cannot_be_flipped_back()
    test_relabelled_face_does_not_lend_direct_weight()
    test_observed_never_moves()
    print("ALL_PASS")
