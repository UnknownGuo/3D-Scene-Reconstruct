import numpy as np
import pytest
from scratch.m3.qa import context_pilot as p


def test_positions():
    a = dict(sample=[dict(ordinal=1)])
    b = dict(records=[dict(id=1, face=7, xyz=[1, 2, 3], pair=[3, 4])])
    idx, xyz = p.locations(a, b)
    assert idx.tolist() == [7] and xyz.tolist() == [[1, 2, 3]]
    with pytest.raises(ValueError):
        p.locations(dict(sample=[dict(ordinal=1, photo=4)]), b)
    for bad in (dict(id=2), dict(xyz=[1, 2]), dict(face=-1), dict(xyz=[1, 2, np.nan])):
        with pytest.raises(ValueError):
            p.locations(a, dict(records=[{**b["records"][0], **bad}]))


def test_alternatives_only_change_requested_class():
    base = np.array([5, 5, 5, 5, 5, 2, 3, 0])
    ctx = np.array([2, 2, 3, 0, 0, 6, 2, 2])
    counts = np.zeros((8, 8), int)
    counts[:, 5] = 4
    counts[:, 2] = [0, 1, 5, 4, 1, 6, 5, 0]
    out = p.options_for(base, counts, ctx)
    assert out["context_all"].tolist() == [2, 2, 3, 5, 5, 6, 2, 2]
    assert out["soil_context"].tolist() == [2, 2, 5, 5, 5, 2, 3, 0]
    assert out["soil_supported"].tolist() == [5, 2, 5, 5, 5, 2, 3, 0]
    assert out["soil_plurality"].tolist() == [5, 5, 2, 5, 5, 2, 3, 0]
    with pytest.raises(ValueError):
        p.options_for(base, counts, ctx + 9)
    with pytest.raises(ValueError):
        p.options_for(base, counts[:-1], ctx)


def test_ambiguity_excluded_from_gain_loss():
    base = np.array([5, 5, 5, 5, 5, 0, 2])
    candidate = np.array([2, 2, 2, 2, 5, 5, 2])
    obs = np.array([2, 5, 3, 0, 5, 5, 0])
    assert p.compare(base, candidate, obs) == dict(
        changed=5, comparable=5, agree=3, gained=2, lost=1, still_wrong=1, unclear=1
    )
    with pytest.raises(ValueError):
        p.compare(base, candidate, obs + 7)


def test_reject_unbound_readings():
    row = dict(group=1, ordinal=1)
    plan = dict(
        classes=[
            "unknown",
            "building",
            "hard_ground",
            "woody_vegetation",
            "grass",
            "bare_soil",
            "water",
            "vehicle",
        ],
        sample=[row],
        strata=[dict(label=5)],
    )
    ratings = dict(classes=plan["classes"], sample=[dict(**row, photo=2)])
    trace = dict(
        classes=plan["classes"],
        sampled=[dict(ordinal=1, final=5, counts=[0, 0, 1, 0, 0, 10, 0, 0])],
    )
    winner = np.array([2])
    counts = np.array([4])
    totals, _ = p.join(plan, ratings, trace, winner, counts)
    assert totals["soil"]["soil_supported"]["gained"] == 1
    for bad in (dict(ordinal=2), dict(group=2), dict(photo=0), dict(photo=True)):
        with pytest.raises(ValueError):
            p.join(
                plan,
                {**ratings, "sample": [{**ratings["sample"][0], **bad}]},
                trace,
                winner,
                counts,
            )
