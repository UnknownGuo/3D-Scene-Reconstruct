import json

import numpy as np
import pytest

from scratch.m3.qa import class_blend as cb


def bound(tmp_path, keep):
    p = tmp_path / "subset.npz"
    np.savez(p, keep=keep)
    data = dict(
        faces=len(keep),
        keep=int(keep.sum()),
        removed=len(keep) - int(keep.sum()),
        product="product",
        limit_m=2,
        sha256=cb.io.sha(p),
    )
    (tmp_path / "report.json").write_text(json.dumps(data))


def test_verify_selection_counts_source_and_digest(tmp_path):
    keep = np.array([True, False, True])
    bound(tmp_path, keep)
    mask, meta = cb.read_selection(tmp_path, "product", 3)
    assert np.array_equal(keep, mask) and meta["removed"] == 1
    for product, n in [("old", 3), ("product", 4)]:
        with pytest.raises(ValueError):
            cb.read_selection(tmp_path, product, n)
    np.savez(tmp_path / "subset.npz", keep=~keep)
    with pytest.raises(ValueError):
        cb.read_selection(tmp_path, "product", 3)
    for invalid in (keep.astype("i4"), np.zeros(3, bool), keep[:, None]):
        bound(tmp_path, invalid)
        with pytest.raises(ValueError):
            cb.read_selection(tmp_path, "product", 3)


def test_preview_ids_point_to_source_without_removed_vertices():
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [1000, 0, 0]], "f")
    f = np.array([[0, 1, 4], [0, 1, 2], [0, 2, 3]], "i4")
    p = dict(
        label_id=np.array([1, 2, 7]),
        evidence_type=np.ones(3, int),
        building_instance_id=np.array([1, 0, 0]),
        vehicle_candidate_id=np.array([0, 0, 2]),
    )
    m = np.array([False, True, True])
    _, (x, y, q, src) = cb.preview_selection(v, f, p, m, 1)
    assert src.tolist() == [1, 2] and len(x) == 4
    np.testing.assert_array_equal(x[y], v[f[src]])
    for k, val in q.items():
        np.testing.assert_array_equal(val, p[k][src])
    assert cb.preview_selection(v, f, p, m, 2) is None
    assert cb.preview_selection(v, f, p, None, 3) is None


def test_subset_does_not_use_production_name(tmp_path):
    with pytest.raises(ValueError, match="separate filename"):
        cb.run(tmp_path, tmp_path / "A_macro7.blend", tmp_path)
