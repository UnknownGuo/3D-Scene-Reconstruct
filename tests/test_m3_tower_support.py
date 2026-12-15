import numpy as np
import pytest
from scratch.m3.qa import tower_support as h


def test_split_no_high_support_does_not_imply_empty():
    take = np.array([True, True, True, True, False])
    shape = np.array([1, 0, 0, 3, 2])
    z = np.array([50, 48, np.nan, 57, 61.0])
    d = h.categories(take, z, shape, 48, 1)
    assert [
        int(d[k].sum())
        for k in ["all", "overlap", "unmatched", "low", "empty", "other_high"]
    ] == [4, 1, 3, 1, 1, 1]
    assert np.array_equal(d["empty"] | d["low"] | d["other_high"], d["unmatched"])
    assert np.array_equal(h.categories(take, z, shape, 48, None)["unmatched"], take)
    with pytest.raises(ValueError):
        h.categories(take, z - 0.01, shape, 50, 1)


def test_depth_three_also_requires_geometric_visibility():
    dist = np.array([0.25, 0.5, 1.0, 2.0, 2.01, np.sqrt(3)])
    ev = np.array([2, 1, 1, 1, 1, 1])
    counts = np.zeros((6, 8), int)
    e = np.zeros((6, 3), int)
    counts[:, 5] = [4, 0, 3, 4, 0, 3]
    counts[:, 6] = [3, 0, 0, 4, 0, 3]
    counts[1, 0] = 5
    e[:, 0] = 10
    e[:, 1] = counts[:, 5] + counts[:, 0]
    e[:, 2] = [1, 0, 0, 4, 0, 3]
    obj = h.group(dist, ev, counts, e)
    assert obj["dist_bins"] == [1, 1, 1, 2, 1]
    assert (obj["within_two"], obj["depth_three"], obj["same_face_three"]) == (5, 3, 2)
    assert obj["have_both"] == 3 and obj["neither"] == 1
    # Cell 2 has matching depth but a different first surface. No evidence there either.
    assert obj["none"] == 3
    assert obj["no_measurement"] == 1 and obj["nearer_majority"] == 1
    assert obj["none"] - (obj["no_measurement"] + obj["nearer_majority"]) == 1
    corrected = counts.copy()
    corrected[2, 6] = 3
    changed = h.group(dist, ev, corrected, e)
    assert (
        changed["none"] == changed["no_measurement"] + changed["nearer_majority"] == 2
    )
    assert changed["same_face_three"] == 2 and changed["depth_three"] == 4
    e[0, 2] = 4
    with pytest.raises(ValueError):
        h.group(dist, ev, counts, e)


def test_depth_overlap_must_reproduce_original_trace(tmp_path):
    take = np.array([True, False, True, True])
    rev = np.array([False, True, True, True])
    cnt = np.zeros((3, 8), int)
    cnt[:, 5] = [22, 45, 8]
    obs = np.empty((3, 3), int)
    obs[:, 0] = [32, 45, 51]
    obs[:, 1] = [25, 45, 8]
    bands = np.zeros((3, 3, 3), int)
    bands[1, :, 1] = [13, 45, 8]
    np.savez(
        tmp_path / "samples.npz",
        take=rev,
        ranges=bands,
        inside=[78, 45, 51],
        measured=[15, 45, 8],
    )
    assert h.check_subset(take, tmp_path, cnt, obs) == 2
    cnt[2, 5] += 1
    with pytest.raises(ValueError):
        h.check_subset(take, tmp_path, cnt, obs)
