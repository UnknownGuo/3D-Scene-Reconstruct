import numpy as np
import pytest
from scratch.m3.qa import ground_vote as gv


def test_frozen_readings():
    assert gv.decode("17?44", 5).tolist() == [1, 7, 0, 4, 4]
    for invalid in ("12", "00?", [1, 2, 3], "128"):
        with pytest.raises(ValueError):
            gv.decode(invalid, 3)


def unit(x):
    return gv.gl.normalize(np.array(x, float))


def test_unanimity_requires_distinct_geographic_cells():
    proto = unit([[1, 0], [1, 0.1], [1, 0.2], [1, 0.3], [1, 0.4], [1, 0.5]])
    query = unit([[1, 0]])
    reference = (proto, np.array([2, 2, 2, 2, 5, 2]), np.array([0, 0, 0, 1, 2, 3]))
    assert gv.unanimous(query, reference, 3).tolist() == [0]
    assert gv.unanimous(query, (proto, reference[1], np.arange(6)), 3).tolist() == [2]
    with pytest.raises(ValueError):
        gv.unanimous(query, reference, 5)
    proto[-1] = proto[0]
    reference[1][-1] = 5
    assert gv.unanimous(query, reference, 3).tolist() == [0]


def test_requires_three_views_and_two_thirds_including_dissent():
    ref = (
        np.r_[np.tile([[1.0, 0.0]], (3, 1)), np.tile([[0.0, 1.0]], (3, 1))],
        np.array([2, 2, 2, 5, 5, 5]),
        np.arange(6),
    )
    sources = np.tile([1, 2, 3, 4, 6], (5, 1))
    sources[1, 2:] = -1
    sources[3, :] = -1
    features = np.zeros((5, 5, 2))
    features[:, :, 0] = sources != -1
    features[0, 3:] = [0, 1]
    features[2, 4] = [0, 1]
    features[4, :] = [0, 1]
    pooled = features.sum(1)
    pooled[[0, 1, 2, 4]] = unit(pooled[[0, 1, 2, 4]])
    opt = dict(neighbours=3, sight=dict(min_views=3, min_agreement=2 / 3, max_views=5))
    args = (features, sources, pooled, ref, opt)
    mean, n, k, proposal = gv.compare_vectors(*args)
    assert proposal.tolist() == [0, 0, 2, 0, 5]
    assert n.tolist() == [5, 2, 5, 0, 5] and k.tolist() == [3, 2, 4, 0, 5]
    sources[0, 0] = 5
    with pytest.raises(ValueError):
        gv.compare_vectors(*args)
    sources[0, 0] = 2
    with pytest.raises(ValueError):
        gv.compare_vectors(*args)


def test_changes_only_ground_soil_to_paving():
    base = np.r_[np.arange(8), 5, 5]
    ground = np.ones(10, bool)
    ground[-1] = False
    pred = np.full(10, 2)
    pred[-2] = 4
    assert gv.change(base, ground, pred).tolist() == [0, 1, 2, 3, 4, 2, 6, 7, 5, 5]
    with pytest.raises(ValueError):
        gv.change(base, ground.astype(int), pred)
