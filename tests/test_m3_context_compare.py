import numpy as np
import pytest

from scratch.m3.qa import context_compare as cc


def test_conflicting_or_unseen_parts_hold_one_whole_face():
    source = np.array([2, 2, 4, 4, 12, 12, 11, 1])
    claims = np.array([6, 2, 2, 2, 0, 1, 6, 2], np.uint8)
    assert cc.unanimous(source, claims).tolist() == [0, 0, 2, 2, 0, 0, 6, 2]
    assert cc.reconcile(claims, source, np.array([1, 4, -1])).tolist() == [
        0,
        0,
        0,
        0,
        0,
        0,
        6,
        0,
    ]
    for bad in [claims[:-1], claims * 3, claims.astype(float)]:
        with pytest.raises(ValueError):
            cc.unanimous(source, bad)


def test_control_check_rejects_moving_reordering_or_transferring_across_faces():
    g = dict(nx=2, ny=2, x0=1, y0=2, step=0.5)
    flat = np.array([0, 1, 3])
    faces = np.array([3, 9, 7])
    names = ["K01", "P01"]
    regions = np.array([1, 1, 2])
    pairs = [
        dict(id=1, xyz=[1.75, 2.75, 12], face=7),
        dict(id=2, xyz=[1.25, 2.25, 0], face=3),
    ]
    labels = [dict(ordinal=1, component="P01"), dict(ordinal=2, component="K01")]

    def pick(p):
        return cc.match(labels, p, g, flat, faces, names, regions)

    assert pick(pairs).tolist() == [2, 0]
    for err in [
        dict(face=9),
        dict(id=3),
        dict(xyz=[1.749, 2.75, 1]),
        dict(xyz=[1.25, 2.75, 1]),
        dict(xyz=[1.25, 2.25, 0]),
    ]:
        with pytest.raises(ValueError):
            pick([{**pairs[0], **err}, pairs[1]])
    with pytest.raises(ValueError):
        pick(pairs[::-1])


def test_all_outcomes_counted_including_no_decision():
    mask = np.array([True, False, True, True])
    totals = cc.summarize(mask, {"trial": np.array([0, 1, 2, 6])})
    assert totals["trial"] == [1, 0, 1, 0, 0, 0, 1, 0]
