import numpy as np
import pytest

from scratch.m3.qa import legacy_review as lr


def test_top_view_partition_keeps_mixed_unassigned_and_rejected_cells():
    old = np.array([[1, 1, 1, 1, 2, 0], [0, 0, 0, 0, 0, 8]])
    reg = np.array([[3, 3, 3, 3, 7, 3], [1, 2, 1, 0, 3, 2]])
    cand = np.array([[9, 0, 4, 2, 0, 8], [0, 9, 4, 0, 0, 4]])
    obj = np.array([[6, 0, 0, 1, 0, 5], [0, 6, 0, 0, 0, 0]])
    rows, out = lr.partition(old, reg, cand, obj)
    assert [r["legacy"] for r in rows] == [1, 2]
    assert rows[0]["candidates"] == {"9": 1, "4": 1, "2": 1}
    assert rows[0]["official"] == {"1": 1, "6": 1}
    assert [rows[0][k] for k in ["assigned", "rejected", "no_candidate"]] == [2, 1, 1]
    assert rows[1]["no_candidate"] == rows[1]["cells"] == 1
    assert out == {"8": 1}
    assert sum(r["cells"] for r in rows) == 5


def test_invalid_assignments_are_not_silently_ignored():
    a = np.ones((2, 2), int)
    for c in (a[1:], a.astype(float), -a, a * 0):
        with pytest.raises(ValueError):
            lr.partition(a, a, c, a)


def test_sites_skip_holes_preserve_empty_slots_and_respect_spacing():
    m = np.ones((20, 20), bool)
    face = np.arange(m.size).reshape(m.shape)
    face[8:13, 8:13] = -1
    sites = lr.select(m, face, 5)
    assert len(set(sites)) == 5 and all(x and face[x] >= 0 for x in sites)
    assert all(
        np.linalg.norm(np.subtract(x, y)) >= 5 for x in sites for y in sites if x != y
    )
    face.fill(-1)
    assert lr.select(m, face, 2) == [None] * 5
    face[2:15, 2:15] = 1
    assert [s is not None for s in lr.select(m, face, 2)] == [True] + [False] * 4
    with pytest.raises(ValueError):
        lr.select(m, face, np.nan)


def test_no_ground_is_not_zero_height():
    assert lr.median(np.array([np.nan, np.nan])) is None
    assert lr.median(np.array([np.nan, -1, 2])) == 0.5


def test_anchored_probe_join_keeps_unmatched_without_nearest_lookup():
    grid = dict(x0=3, y0=-2, step=0.5, nx=2, ny=1)
    old = np.array([[7, 0]])
    p = dict(
        probes=[
            dict(index=i, key=f"S{i}", xyz=[x, -1.9, -1])
            for i, x in enumerate((3.1, 3.5), 1)
        ]
    )
    q = dict(
        probes=[
            dict(
                index=z["index"],
                key=z["key"],
                role="low",
                zone="EC",
                class_id=1,
                object=4,
                candidate=5,
                evidence=2,
                val_photos=1,
            )
            for z in p["probes"]
        ]
    )
    k = lr.place_probes(grid, old, p, q)
    assert k[0][0]["key"] == "S2" and k[7][0]["key"] == "S1"
    assert "xyz" not in str(k)
    p["probes"][0]["xyz"][0] = 2.99
    with pytest.raises(ValueError, match="outside"):
        lr.place_probes(grid, old, p, q)
    q["probes"].reverse()
    with pytest.raises(ValueError, match="order"):
        lr.place_probes(grid, old, p, q)
