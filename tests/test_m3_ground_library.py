from pathlib import Path
import numpy as np
import pytest
from scratch.m3.qa import ground_library as gl


def test_ground_has_height_up_support_and_mesh():
    opt = gl.options(Path(gl.__file__).with_suffix(".json"))
    n = 10
    t = {k: np.ones((1, n), float) for k in ("up", "terrain", "top", "face", "nearest")}
    t["spread"] = np.zeros((1, n))
    reg = np.ones((1, n), int)
    for i, (k, v) in enumerate(
        [
            ("face", -1),
            ("up", 0.2),
            ("top", 2.0),
            ("terrain", np.nan),
            ("spread", 4.0),
            ("nearest", 11.0),
            ("spread", -1),
            ("nearest", np.nan),
        ]
    ):
        t[k][0, i] = v
    reg[0, 8] = 2
    assert gl.ground_mask(t, reg, opt["geometry"]).tolist() == [[False] * 9 + [True]]
    with pytest.raises(ValueError):
        gl.ground_mask(t, reg.T, opt["geometry"])


def test_separate_strata():
    reg = np.repeat([3, 1], 8)
    label = np.tile([5, 2, 4, 1, 0, 7, 6, 3], 2)
    assert gl.tags(reg, label).tolist() == [
        1,
        2,
        3,
        4,
        4,
        4,
        4,
        4,
        5,
        6,
        7,
        8,
        8,
        8,
        8,
        8,
    ]
    with pytest.raises(ValueError):
        gl.tags(reg - 1, label)
    with pytest.raises(ValueError):
        gl.tags(reg, label + 1)


def test_exemplars_exclude_duplicate_faces_close_neighbours_and_bad_evidence():
    pts = np.c_[np.array([1.0, 1.2, 9.0, 18.0, 34.0, 45.0]), np.zeros((6, 2))]
    face = np.array([1, 2, 3, 4, 4, 5])
    feat = np.eye(6)
    opts = dict(seed=74, per_label=5, soil_per_zone=5, training_spacing_m=6)
    groups = np.array([1, 1, 2, 1, 2, 1])
    ok = np.array([1, 1, 1, 1, 1, 0], bool)
    sel = gl.representatives(pts, face, groups, feat, ok, opts)
    assert set(face[sel]) in ({1, 3, 4}, {2, 3, 4}) and len(sel) == 3
    again = gl.representatives(pts, face, groups, feat, ok, opts)
    assert np.array_equal(again, sel)
    with pytest.raises(ValueError):
        gl.representatives(pts, face, groups, feat * 0, ok, opts)


def test_gather_uses_actual_interpolation_and_rejects_val(tmp_path, monkeypatch):
    receipt = tmp_path / "1.json"
    receipt.write_text("bound")
    args = (
        [(1, "train", np.array([4, 4]))],
        tmp_path,
        "key",
        dict(dim=2),
        {},
        dict(features={"1": gl.digest(receipt)}),
        2,
    )
    z = np.array([[[1.0, 0], [0, 1]], [[1, 0], [0, 1]]])
    monkeypatch.setattr(gl.pp, "cache_record", lambda *args: z)
    a = (1.0, 1, None, [2, 2], 0.03)
    b = (0.8, 5, None, [2, 2], 0.04)
    matrix, source, pooled = gl.gather([[a], []], *args)
    np.testing.assert_allclose(pooled, [[2 ** (-0.5)] * 2, [0, 0]], rtol=1e-6)
    assert source.tolist() == [[1, -1], [-1, -1]] and not matrix[:, 1, :].any()
    for bad in ([[a, b]], [[a, a]]):
        with pytest.raises(ValueError):
            gl.gather(bad, *args)
    receipt.write_text("changed")
    with pytest.raises(ValueError):
        gl.gather([[a]], *args)
