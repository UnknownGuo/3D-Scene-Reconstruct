from scratch.m3.qa import paving_disputes as d
import numpy as np
import pytest


def build():
    table = np.array(
        [
            [5 + 10 * (i % 2), 7 + i % 4, core, ref, i + 1, 10 + core, 0.03]
            for core in (1, 0)
            for i, ref in enumerate([2, 2, 5, 5, 5, 0, 7, 2, 2, 5, 6, 0])
        ]
    )
    exp = {
        k: dict(
            changed_by_reference=[n * x for x in [2, 0, 4, 0, 0, 4, 1, 1]],
            no_reference=2 * n,
            changed=10 * n,
            gained=4 * n,
            lost=4 * n,
            net_agreement=0,
        )
        for k, n in (("E", 2), ("EC", 1), ("outside", 1))
    }
    return table, exp


def test_sample_grid_is_stratified_by_actual_reference():
    t, e = build()
    counts, first = d.pick(t, e, quota=3)
    assert len(set(first)) == 12 and np.array_equal(first, d.pick(t, e, quota=3)[1])
    assert counts["E"]["triangles"]["mixed"] > 0
    assert counts["E"]["faces_hit"] == 4
    assert counts["E"]["views"]["total"] == 2
    assert (
        sum(counts["E"]["views"][k] for k in ("more_paving", "more_soil", "tie")) == 2
    )
    for core in (1, 0):
        for ref in (2, 5):
            assert ((t[first, 2] == core) & (t[first, 3] == ref)).sum() == 3


def test_reject_different_pixels_or_counts():
    t, e = build()
    with pytest.raises(ValueError):
        d.pick(t, e, quota=5)
    for j, x in ((0, 0), (2, 2), (3, 0), (3, -1), (5, float("nan")), (6, 0)):
        t0 = t.copy()
        t0[0, j] = x
        with pytest.raises(ValueError):
            d.pick(t0, e, quota=3)
    t0 = t.copy()
    t0[2, [0, 4, 5]] = t[1, [0, 4, 5]]
    with pytest.raises(ValueError):
        d.pick(t0, e, quota=3)
    e["EC"]["net_agreement"] = 2
    with pytest.raises(ValueError):
        d.pick(t, e, quota=3)


def test_both_crops_are_the_same_photo_with_one_label():
    rows = [
        dict(id=i + 1, zone=z, face=i, pair=[dict(gi=5), dict(gi=5)], mask=ref)
        for i, (z, ref) in enumerate(
            [("EC", 5), ("EC", 2), ("outside", 2), ("outside", 5)]
        )
    ]
    obs = np.array([2, 5, 0, 7])
    result, sites = d.compare(rows, obs, 1)
    assert (
        result["E"]["lost"]["photographed_paving"] == result["E"]["lost"]["other"] == 1
    )
    assert result["EC"]["gained"]["photographed_soil"] == 1
    assert sites[2]["photo"] is None and result["outside"]["gained"]["unclear"] == 1
    with pytest.raises(ValueError):
        d.compare(rows, obs[1:], 1)
    rows[1]["pair"][1]["gi"] = 15
    with pytest.raises(ValueError):
        d.compare(rows, obs, 1)
