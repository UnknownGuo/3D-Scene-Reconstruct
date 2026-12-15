import numpy as np
import pytest
from scratch.m3.qa import stratified_sample as s


def test_all_30_strata_include_only_one_kind_of_unknown():
    lab = np.array([0] + [i for i in range(1, 8) for _ in range(2)], np.uint8)
    ev = np.array([0] + [1, 2] * 7, np.uint8)
    keys, tag = s.buckets(np.arange(30) < 15, np.tile(lab, 2), np.tile(ev, 2))
    assert len(keys) == len(set(keys)) == 30
    assert tag.tolist() == list(range(1, 31)) and keys[15] == ("outside", 0, 0)
    with pytest.raises(ValueError):
        s.buckets(np.ones(15, bool), lab, np.ones(15, int))


def test_random_pool_keeps_small_groups_and_ignores_excluded_rows():
    tags = np.array([1] * 50 + [4, 4, 3])
    valid = np.ones(len(tags), bool)
    valid[50] = False
    opt = dict(pool=10, per_label=3, seed=912)
    ids = s.draw_pool(tags, valid, opt)
    assert len(ids) == len(set(ids)) == 12 and 50 not in ids and 51 in ids and 52 in ids
    assert np.array_equal(ids, s.draw_pool(tags, valid, opt))
    assert np.array_equal(ids[:10], s.draw_pool(tags[:50], valid[:50], opt))
    with pytest.raises(ValueError):
        s.draw_pool(tags, valid, dict(opt, per_label=11))


def test_old_face_and_old_neighbourhood_are_both_excluded():
    xy = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 6.0], [1.0, 1.0]])
    before = [dict(face=3, xyz=[0.0, 0.0, 1.0])]
    assert s.available(xy, np.arange(1, 5), before, 3.0).tolist() == [
        False,
        True,
        False,
        False,
    ]
    with pytest.raises(ValueError):
        s.available(xy, np.arange(1, 5), [], 3.0)
