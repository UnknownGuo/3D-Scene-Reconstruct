import numpy as np
import pytest

from scratch.m3.qa import paired_geometry as pg


def test_pair_includes_losses_and_missing():
    a = np.array([0.3, 0.1, -0.2, -0.4, 0.6, 0.9, np.inf, np.inf, np.inf])
    b = np.array([-0.3, -0.31, np.inf] * 3)
    d = pg.change(a, b)
    assert d["transitions"] == [[1, 1, 1]] * 3
    assert d["common"] == 4 and d["paired_delta"]["n"] == 4
    assert d["gained"] == d["lost"] == 2 and d["total"] == 9
    for bad in (np.nan, -np.inf):
        with pytest.raises(ValueError):
            pg.change(a, np.full(9, bad))
    assert pg.change(np.full(3, np.inf), np.zeros(3))["new_on_common"] == {"n": 0}


def test_masks_propagate_to_views():
    x = np.array([0, 1, 1, 1, 0])
    one = np.array([True, False])
    a = dict(
        distance=np.array([1.0, 0.2]),
        first_face=np.array([-1, 1, 3, 0, 2]),
        signed_hit_m=np.array([np.inf, 0, 0, 0, 1.4]),
    )
    b = dict(
        distance=np.array([0.1, 0.8]),
        first_face=np.ones(5, int),
        signed_hit_m=np.array([0.1, -0.3, 0.4, 0.5, -0.2]),
    )
    out = pg.paired(a, b, x, one)
    assert out["points"]["gained"] == 1 and out["rays"]["gained"] == 2
    assert out["rays"]["common"] == 1
    assert np.isclose(out["rays"]["paired_delta"]["p50"], -1.2)
    with pytest.raises(ValueError):
        pg.paired(a, b, x + 1, one)
    with pytest.raises(ValueError):
        pg.paired(a, b, x, one.astype(int))
    a["first_face"][0] = 0
    with pytest.raises(ValueError):
        pg.paired(a, b, x, one)


def test_foreign_or_mutated_validation(tmp_path):
    from scratch.m3.rf.solve import publish

    t = tmp_path / "check.json"
    publish(t, dict(meta=dict(split="test")))
    with pytest.raises(ValueError):
        pg.run(tmp_path, tmp_path, "x", "y", tmp_path / "out.json")
    data = dict(candidates=dict(x=dict(sha256="0" * 64)))
    (tmp_path / "x.npz").write_text("other")
    with pytest.raises(ValueError):
        pg.bound(tmp_path, data, "x", {}, {})
    with pytest.raises(ValueError):
        pg.bound(tmp_path, data, "../x", {}, {})
