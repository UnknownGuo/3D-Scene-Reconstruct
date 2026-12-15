from copy import deepcopy
import numpy as np
import pytest

from scratch.m3.qa import core_checkpoints as c


def plan():
    return dict(
        near_radius_m=1.5,
        legacy_radius_m=1.5,
        legacy=[[0.0, 0.0, 9.0]],
        probes=[
            dict(
                index=1,
                key="A",
                xyz=[0.0, 0.0, 10.0],
                role="residential",
                views=[5, 11],
            ),
            dict(
                index=2,
                key="A",
                xyz=[-1.0, -1.0, 10.0],
                role="residential",
                views=[5, 11],
            ),
            dict(
                index=3,
                key="B",
                xyz=[1.0, 1.0, 10.0],
                role="residential",
                views=[5, 11],
            ),
        ],
        views={"5": {"split": "val"}, "11": {"split": "train"}},
    )


def test_photo_set_is_bound():
    d = plan()
    c.check_plan(d)
    for indices in ([5, 5], [5, 10], [5, 11, 9], [5]):
        x = deepcopy(d)
        x["probes"][0]["views"] = indices
        with pytest.raises(ValueError):
            c.check_plan(x)
    d["views"]["11"]["split"] = "val"
    with pytest.raises(ValueError, match="split"):
        c.check_plan(d)


@pytest.mark.parametrize(
    "key,new",
    [
        ("xyz", [np.nan, 0, 1]),
        ("index", 3),
        ("role", "other"),
        ("xyz", [-1.0, -1.0, 10.0]),
    ],
)
def test_malformed_plan(key, new):
    d = plan()
    d["probes"][0][key] = new
    with pytest.raises(ValueError):
        c.check_plan(d)


def grid():
    return dict(nx=5, ny=5, x0=-2.5, y0=-2.5, step=1.0)


def test_fixed_disk_with_misses_and_real_height():
    g = grid()
    z = np.full((5, 5), np.nan)
    assert c.anchors(g, z, plan()) == [dict(cells=9, hit=0, median_z_m=None)]
    z[2, 2] = 0.0
    z[2, 3] = 10.0
    z[4, 4] = 100.0
    assert c.anchors(g, z, plan()) == [dict(cells=9, hit=2, median_z_m=5.0)]
    assert len(c.disk(g, [0.0, 0.0], 1.0)[0]) == 5
    with pytest.raises(ValueError):
        c.disk(g, [22, 23], 1.0)
    with pytest.raises(ValueError):
        c.anchors(g, z[:2], plan())


def test_candidates_include_rejected_and_unseeded():
    bodies = [{"core": 1, "building": None}, {"core": 2, "building": 1}]
    lab = np.array([1, 1, 1, 4])
    ids = np.array([0, 1, 0, 0])
    seed = np.array([1, 2, 0, 0])
    c.membership(bodies, lab, seed, ids)
    for wrong in (
        ids[::-1],
        np.array([1, 1, 0, 0]),
        np.ones(4),
        np.array([0, 2, 0, 0]),
    ):
        with pytest.raises(ValueError):
            c.membership(bodies, lab, seed, wrong)
    with pytest.raises(ValueError):
        c.membership(bodies, lab, np.array([1, 2, 2, 1]), ids)
    with pytest.raises(ValueError):
        c.membership(bodies, lab, np.array([0, 2, 0, 0]), ids)
    with pytest.raises(ValueError):
        c.membership(bodies * 2, lab, seed, ids)


def data():
    z = np.full((5, 5), 10.0)
    b = np.ones((5, 5), int)
    reg = np.full((5, 5), 7)
    reg[1, 1] = 5
    return dict(
        top=z,
        label=b.copy(),
        object=b.copy(),
        candidate=b.copy(),
        evidence=b.copy(),
        region=reg,
    )


def test_nearby_does_not_repair_a_missing_center_or_count_outside():
    d = data()
    d["top"][2, 2] = np.nan
    d["label"][2, 2] = 8
    for k in ("object", "candidate", "evidence"):
        d[k][2, 2] = 0
    rows = c.sample(plan(), grid(), d)
    assert rows[0]["class_id"] == 8 and rows[0]["delta_z_m"] is None
    assert rows[0]["nearby"]["objects"] == {"1": 8}
    assert rows[0]["nearby"]["labels"] == [0, 8, 0, 0, 0, 0, 0, 0, 1]
    assert rows[1]["zone"] == "outside"
    assert rows[1]["val_photos"] == 1
    a, shared = c.groups(rows)
    assert a["A"]["objects"] == [] and a["A"]["nearby"] == [1]
    assert a["A"]["inside"] == 1 and a["A"]["outside"] == 1
    assert shared == {"1": ["A", "B"]}


def test_control_outside_is_not_clamped():
    p = plan()
    p["probes"][0]["xyz"] = [-3.0, 0.0, 10.0]
    with pytest.raises(ValueError, match="outside"):
        c.sample(p, grid(), data())


def test_historical_overlay_not_reused_as_single_building():
    d = data()
    sel = np.nonzero(np.eye(5, dtype=bool))
    ref = np.array([6.0, 2.0, 10.0, 11.0, 15.0])
    v = c.support(sel, d, ref)
    assert v["median_delta_z_m"] == 0
    assert v["median_abs_delta_z_m"] == 4
    assert v["hit"] == 5 and v["candidates"] == {"1": 5}
    p = plan()
    p["probes"][2]["role"] = "complex"
    _, shared = c.groups(c.sample(p, grid(), data()))
    assert not shared
