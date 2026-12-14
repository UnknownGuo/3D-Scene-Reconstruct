#!/usr/bin/env python3
"""T11 regression: local ground, shared hole budget, surface gates."""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import gate3_vote as v  # noqa: E402
import vote_ops  # noqa: E402


def test_local_ground():
    pts = np.array([[x, y, 0.0] for x in range(-5, 6, 2) for y in range(-5, 6, 2)], float)
    pts = np.vstack([pts, [[0, 0, 20.0]]])  # a roof point must not set ground
    g = vote_ops.estimate_local_ground(pts, (0, 0), radius=8, percentile=5)
    assert abs(g) < 1e-9, g
    assert vote_ops.estimate_local_ground(pts, (100, 100), radius=2) is None
    print("PASS local_ground", g)


def test_hole_budget_dedup():
    # 1501 candidates, duplicate pixel every 10
    c = [{"frame": "f", "pixel": i % 1400, "class": "water"} for i in range(1501)]
    out = vote_ops.sample_hole_candidates(c, 500)
    assert len(out) <= 500 and len(out) > 0
    keys = [(x["frame"], x["pixel"]) for x in out]
    assert len(keys) == len(set(keys))
    assert len(vote_ops.sample_hole_candidates(c, 0)) == 0
    small = vote_ops.sample_hole_candidates(c[:7], 500)
    assert len(small) == 7
    print("PASS hole_budget", len(out))


def test_building_allows_roof_and_wall():
    nz = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    # macro7 building is not in horizontal/vertical sets: no hard normal gate
    assert v.normal_ok("building", nz).tolist() == [True] * 5
    # The gate function still implements the legacy vertical rule when configured.
    old = v.VERT_CLASSES
    try:
        v.VERT_CLASSES = {"building_facade_concrete"}
        assert v.normal_ok("building_facade_concrete", nz).tolist() == \
            [False, False, True, False, False]
    finally:
        v.VERT_CLASSES = old
    print("PASS building_whole")


if __name__ == "__main__":
    test_local_ground()
    test_hole_budget_dedup()
    test_building_allows_roof_and_wall()
    print("ALL_PASS")
