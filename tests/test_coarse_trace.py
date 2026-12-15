import numpy as np
import pytest

from scratch.m3.qa import coarse_trace as t

G = dict(x0=-2.0, y0=-1.0, step=1.0, nx=4, ny=2)
OPT = dict(sight_stride=1, range_differences_m=[0.5, 1, 2], tile_m=2, z_tolerance_m=0.5)


def test_projection_sample_fixed():
    k = np.array([[1, 0, 3, 1], [3, 1, 3, 3]], np.uint8)
    a = np.ones((2, 4), float)
    a[0, 0] = np.nan
    mask, q = t.sample(G, a, k, 2)
    assert np.nonzero(mask)[1].tolist() == [2]
    assert q.tolist() == [[0.5, -0.5, 1]]
    with pytest.raises(ValueError):
        t.sample(G, a, k, 0)


def test_first_obstruction_sign_and_range():
    p = np.array([[0.5, 0.5], [1.5, 0.5], [0.5, 1.5], [1.5, 1.5], [-250, 0]])
    z = np.full(5, 5.0)
    valid = np.array([1, 1, 1, 1, 0], bool)
    n = np.zeros((3, 2, 2))
    n[0, 0, 0] = n[0, 0, 1] = n[0, 1, 0] = 1
    idx, delta = t.ranges(
        p,
        z,
        valid,
        np.array([0.5, 0.5, 0.5, 0.5]),
        np.array([[4.0, 5.0], [6.0, 7.0]]),
        n,
    )
    assert idx.tolist() == [0, 1, 2]
    np.testing.assert_allclose(delta, [-1, 0, np.sqrt(5)])
    assert t.bins(delta, 0.5).tolist() == np.eye(3, dtype=bool).tolist()
    assert t.bins(delta, 1)[:, 1].tolist() == [True, True, False]


def test_closest_retained_z():
    a = np.array([[5.0, 2.0, np.nan, 4.0], [0.0, 0.0, 0.0, 0.0]])
    seen = np.zeros((2, 4), bool)
    err = np.full((2, 4), np.inf)
    t.add_points(
        G,
        a,
        np.array([[-2, -1, 3], [-1.7, -0.5, 4], [-0.9, -0.2, 2.5], [0.1, -1, 0]]),
        seen,
        err,
    )
    assert seen[0].tolist() == [True, True, True, False]
    assert err[0].tolist() == [1, 0.5, np.inf, np.inf]
    with pytest.raises(ValueError):
        t.add_points(G, a, np.array([[2, -1, 3]]), seen, err)


def setup_arr():
    def ar(seq):
        return np.array(seq).reshape(2, 4)

    top = np.array([[np.nan] * 4, [5] * 4])
    groups = ar([0, 0, 1, 2, 0, 1, 2, 2])
    v = dict(
        count=ar([0, 2, 3, 3, 1, 3, 5, 2]),
        groups=groups,
        kept=ar([0, 0, 0, 1, 0, 0, 1, 1]).astype(bool),
        top=top,
        delta_z=ar([np.inf] * 6 + [1, 0.5]),
        delta=np.where(groups > 1, 2, np.nan),
        flat=groups > 1,
        transition=groups > 1,
        alert_m=1,
    )
    b = np.array([[3, 1, 1], [1, 1, 1], [0, 3, 0], [1, 0, 0]])
    s = dict(
        take=np.isfinite(top),
        inside=np.array([5, 4, 4, 2]),
        measured=b.sum(axis=1),
        ranges=np.repeat(b[None], 3, axis=0),
    )
    return v, s


def test_exclusive_ledger_and_area_sums():
    v, s = setup_arr()
    k = np.array([[1, 1, 3, 5], [1, 5, 7, 1]], np.uint8)
    z, tiles = t.audit(G, k, v, s, OPT)
    e = z["E"]
    assert len(tiles) == 4
    assert sum(x["cells"] for x in tiles) == 6
    assert e["cells"] == 8 and e["missing"] == 4 and e["kept"] == 3
    assert e["transition_gap"] == 1 and e["flat_transition_jump"] == 3
    assert all(x == 1 for x in e["ledger"].values()) and len(e["ledger"]) == 8
    assert e["sight"]["sites"] == 4 and e["sight"]["measured"] == 12
    assert e["sight"]["by_tolerance"][0]["majority_nearer"] == 1
    v["kept"][0, 0] = True
    with pytest.raises(ValueError):
        t.audit(G, k, v, s, OPT)


def test_training_sight_counts(monkeypatch):
    p = (np.eye(3), np.zeros(3), np.array([1, 1, 1, 1]), np.array([2, 2]))
    d = np.ones((2, 2))
    n = np.zeros((3, 2, 2))
    n[2] = 1
    poses = dict(a=p, b=p, c=p)
    monkeypatch.setattr(t.dc, "maps", lambda *args: (d, n))
    grid = dict(G, nx=2, x0=-1)
    top = np.full((2, 2), 1.0)
    top[0, 1] = np.nan
    v = t.sight(
        None, poses, list(poses), np.eye(4), poses, grid, top, np.ones_like(top), OPT
    )
    assert len(v["measured"]) == 3
    assert (v["ranges"][:, :, 1] == 3).all()
    assert v["ranges"].sum() == 27


def test_options():
    t.options(OPT)
    for kw in (
        dict(tile_m=0),
        dict(range_differences_m=[1, 0.5]),
        dict(z_tolerance_m=float("nan")),
        dict(sight_stride=True),
    ):
        with pytest.raises(ValueError):
            t.options(dict(OPT, **kw))
