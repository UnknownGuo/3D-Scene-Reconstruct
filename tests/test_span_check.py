"""Deletion masks must never create unsupported surfaces or lose identity."""

import numpy as np
import pytest

from scratch.m3.qa.span_check import clearance, select, recast, ownership


def test_unaligned_ply_uses_native_numpy_buffer():
    from scratch.m3.qa.span_check import native_vertices

    buf = bytearray(37)
    v = np.frombuffer(buf, offset=1, dtype="<f4").reshape(3, 3)
    v[1, 1] = 3.25
    assert not v.flags.aligned
    new = native_vertices(v)
    assert new.flags.aligned and new.flags.c_contiguous
    assert memoryview(new).format == "f"
    np.testing.assert_array_equal(new, v)


def test_keep_large_triangle_even_when_centroid_is_far():
    v = np.array(
        [
            [0.0, 0, 0],
            [20.0, 0, 0],
            [0.0, 20, 0],
            [20.0, 20, 0],
            [20.0, 21, 0],
            [21.0, 20, 0],
        ]
    )
    f = np.array([[0, 1, 2], [3, 4, 5]])
    low = clearance(v[:1], v, f)
    assert low[0] == 0
    assert 25 < low[1] <= np.linalg.norm(v[3])
    assert select(low, 0.5).tolist() == [True, False]


def test_clearance_is_a_uniform_lower_bound():
    rng = np.random.default_rng(313)
    v = rng.normal(0, 4, (150, 3))
    f = np.arange(150).reshape(-1, 3)
    p = rng.normal(0, 0.3, (30, 3))
    low = clearance(p, v, f)
    for w in rng.dirichlet([1, 1, 1], size=15):
        samples = (v[f] * w[None, :, None]).sum(1)
        ref = np.linalg.norm(samples[:, None, :] - p, axis=2).min(1)
        assert np.all(low <= ref + 1e-10)
    assert select(np.array([2.0, 2.1]), 0.5).tolist() == [True, False]


def test_old_hole_remains_empty_and_lower_hit_has_original_id(monkeypatch):
    def fake(scene, xy, ceiling):
        assert xy.tolist() == [[0.75, 0.25], [1.25, 0.25]]
        return np.array([-1, 1]), np.array([np.nan, 2.0])

    monkeypatch.setattr("scratch.m3.qa.span_check.geometry.topdown", fake)
    base = {"face": np.array([[0, 1, 1, -1]]), "top": np.array([[4.0, 3, 3, np.nan]])}
    grid = dict(x0=0, y0=0, step=0.5, nx=4, ny=1)
    kept = np.array([1, 0, 1], bool)
    out = recast(None, grid, base, kept, np.flatnonzero(kept), 10.0)
    assert out.tolist() == [[0, -1, 2, -1]]
    with pytest.raises(ValueError):
        recast(None, grid, base, kept, np.array([2, 0]), 10.0)
    base["top"][0, 2] = 1.0
    with pytest.raises(ValueError):
        recast(None, grid, base, kept, np.flatnonzero(kept), 10.0)


def test_diagnose_dropped_and_shortened_objects():
    pack = dict(
        building_instance_id=np.array([0, 1, 1, 2]),
        vehicle_candidate_id=np.array([1, 0, 0, 0]),
    )
    out = ownership(pack, np.array([True, True, False, False]))
    assert out["building_instance_id"] == dict(removed_faces=2, touched=2, lost=1)
    assert out["vehicle_candidate_id"]["touched"] == 0


def test_reject_corrupt_or_empty_candidates():
    for d in ([-1], [np.nan], [np.inf], [], [3.0, 9.0]):
        with pytest.raises(ValueError):
            select(np.array(d), 0.5)
    with pytest.raises(ValueError):
        clearance(np.array([[0, 0, 0]]), np.zeros((4, 3)), np.array([[-1, 2, 1]]))
    with pytest.raises(ValueError):
        ownership(dict(vehicle_candidate_id=np.array([2])), np.array([True, False]))
