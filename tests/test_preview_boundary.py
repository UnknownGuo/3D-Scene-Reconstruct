import json
from pathlib import Path
import numpy as np
import pytest
from scratch.m3.qa import (
    preview_boundary as guard,
    preview_lod as lod,
    instance_scene as io,
)


def toy():
    f = np.array([[0, 1, 2], [0, 2, 3]], "i4")
    v = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], "f")
    a = dict(
        label_id=np.ones(2, "u1"),
        evidence_type=np.full(2, 2, "u1"),
        building_instance_id=np.zeros(2, "i4"),
        vehicle_candidate_id=np.zeros(2, "i4"),
    )
    return v, f, a


def test_open_edges_and_original_vertex_pinning():
    v, f, a = toy()
    fixed, required, n = guard.protect(v, f)
    assert n == 4 and fixed.all() and required.tolist() == [0, 1]
    # A closed tetrahedron has no open edge. Vertex contacts are not welded.
    tet = np.array([[0, 1, 2], [3, 2, 1], [3, 0, 2], [3, 1, 0]])
    assert not guard.open_edges(tet, 4).any()
    assert guard.open_edges(np.vstack((tet, tet[:1])), 4).tolist() == [
        True,
        True,
        True,
        False,
    ]
    assert guard.open_edges(np.vstack((tet, [[0, 4, 5]])), 6).tolist() == [
        True,
        False,
        False,
        False,
        True,
        True,
    ]
    p = lod.collapse(v, f, a, 4, fixed=fixed)
    guard.check_pinned(v, f, required, p)
    assert p[3].tolist() == [0, 1]
    p[0][1, 0] += 0.1
    with pytest.raises(ValueError):
        guard.check_pinned(v, f, required, p)
    for bad in (fixed[:-1], fixed.astype(int)):
        with pytest.raises(ValueError):
            lod.collapse(v, f, a, 1, fixed=bad)


def test_distinguish_wrong_category_from_spurious_coverage():
    s = np.array([0, -1, 1, 2, -1, 0])
    p = np.array([1, 2, -1, 0, -1, 1])
    y = guard.counts(s, p, np.array([0, 1, 3]), np.array([2, 0, 3]), np.ones(6, bool))
    assert y == dict(cells=6, missing=2, extra=1, lost=1, visible_union=5, same_class=2)
    with pytest.raises(ValueError):
        guard.counts(s, p, np.array([0, 1, 3]), np.array([2, 0]), np.ones(6, bool))


def test_refinement_locks_true_lost_and_displaced_source():
    fixed = np.zeros(9, bool)
    f = np.arange(9).reshape(3, 3)
    src = np.array([[[1, -1, 0]]])
    p = np.array([[[-1, 0, 1]]])
    loc = (np.zeros(9, int), np.full(9, 2))
    # The final cell is immediately next to the mismatch, so it is also protected.
    assert guard.extend(fixed, f, np.array([2, 0]), src, p, loc, 0) == 9
    assert fixed.all()
    assert guard.extend(fixed, f, np.array([2, 0]), src, p, loc, 0) == 0


def test_selected_parent_binding():
    v, f, a = toy()
    x, y, q, ids = guard.source(v, f, a, np.array([False, True]))
    assert ids.tolist() == [1] and np.array_equal(x[y], v[f[1:]])
    for z in [np.zeros(2, bool), np.ones(3, bool), np.array([0, 1])]:
        with pytest.raises(ValueError):
            guard.source(v, f, a, z)


def test_locked_preview_replay_is_closed_to_foreign_masks(tmp_path):
    v, f, a = toy()
    fixed = np.ones(len(v), bool)
    p = lod.collapse(v, f, a, 1, fixed=fixed)
    z = tmp_path / "protected.npz"
    np.savez(z, fixed=fixed)
    report = dict(
        manifest="root",
        subset=None,
        selection=io.sha(z),
        code=io.sha(Path(guard.__file__)),
        algorithm=io.sha(Path(lod.__file__)),
        final=dict(triangles=2, all_phases_different=0),
        step_m=1,
        pinned=4,
        signature=guard.fingerprint(*p),
    )
    t = tmp_path / "audit.json"

    def read(m):
        return guard.restore(tmp_path, "root", None, v, f, m, None, 100)

    t.write_text(json.dumps(report))
    assert read(a)[1] == io.sha(t)
    with pytest.raises(ValueError):
        read(dict(a, label_id=np.array([1, 2])))
    for key, value in [
        ("manifest", "unknown"),
        ("selection", "bad"),
        ("signature", "bad"),
        ("final", dict(triangles=2, all_phases_different=1)),
    ]:
        t.write_text(json.dumps(dict(report, **{key: value})))
        with pytest.raises(ValueError):
            read(a)


def test_rim_halo_locks_valid_perimeter_and_keeps_far_cells_free():
    a = np.ones((7, 7), bool)
    a[3, 3] = False
    locked = guard.rim_halo(a)
    assert locked[3, 3] and locked[3, 1] and locked[2, 2] and not locked[1, 1]
    assert len(guard.PHASES) == len(set(guard.PHASES)) == 16
    assert guard.AUDIT not in guard.PHASES
    with pytest.raises(ValueError):
        guard.rim_halo(np.zeros_like(a))


def test_no_reuse_of_parent_removed_from_comparison(tmp_path):
    v, f, a = toy()
    keep = np.array([False, True])
    x, y, b, ids = guard.source(v, f, a, keep)
    fixed = np.ones(len(x), bool)
    p = lod.collapse(x, y, b, 1, fixed=fixed)
    z = tmp_path / "protected.npz"
    np.savez(z, fixed=fixed)
    key = {"removed": 1, "report": "test"}
    report = dict(
        manifest="r",
        subset=key,
        selection=io.sha(z),
        code=io.sha(Path(guard.__file__)),
        algorithm=io.sha(Path(lod.__file__)),
        final=dict(triangles=1, all_phases_different=0),
        step_m=1,
        pinned=3,
        signature=guard.fingerprint(*p),
    )
    (tmp_path / "audit.json").write_text(json.dumps(report))
    value, _ = guard.restore(tmp_path, "r", key, v, f, a, keep, 5)
    assert value[1][-1].tolist() == [1]
    with pytest.raises(ValueError):
        guard.restore(tmp_path, "r", key, v, f, a, None, 5)
