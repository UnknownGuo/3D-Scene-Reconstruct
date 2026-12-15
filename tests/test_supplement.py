import json
from pathlib import Path

import numpy as np
from scratch.m3.refine import supplement as mod


def opts():
    return json.loads(Path(mod.__file__).with_suffix(".json").read_text())


def test_gate_needs_directions_and_excludes_vehicles():
    x = dict(
        face=np.arange(4),
        score=np.eye(4),
        positive=np.array([[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 3, 0], [0, 0, 0, 4]]),
        sightlines=np.array([6, 7, 3, 10]),
    )
    assert mod.strong(x, opts())[0].tolist() == [0]


def test_abstention_when_anchors_or_survey_conflict():
    opt = opts()
    group = np.array([0, 1, 2, 1, 1])
    label = np.array([1, 2, 3, 4, 5])
    nearby = label[:, None] * np.ones((5, opt["neighbors"]), dtype=int)
    dist = np.ones_like(nearby)
    height = np.array([20.0, 0, 4, 0, 0])
    nz = np.array([1, 0.99, 0.71, 0.89, 0.9])
    votes = np.zeros((5, 8))
    app = dict(
        views=np.full(5, 8),
        positive=np.array([0, 1, 7, 8, 0]),
        supported=np.array([False, False, True, True, False]),
    )

    def result():
        return mod.propose(group, nearby, dist, height, nz, votes, app, opt)[0]

    np.testing.assert_array_equal(result(), label)
    height[0] = 1
    nearby[1, 1] = 5
    votes[2, 1] = 1
    votes[3, 7] = 1
    height[4] = np.nan
    assert not result().any()
    height[0] = 12
    votes[0, 6] = 1
    assert not result().any()


def test_colour_is_not_a_ground_class_on_its_own():
    v = np.ones(1)
    near = np.full((1, 14), 4)
    lab, _ = mod.propose(
        v,
        near,
        3 * near,
        v * 0.1,
        v,
        np.zeros((1, 8)),
        dict(views=v * 10, positive=v * 9, supported=v > 0),
        opts(),
    )
    assert int(lab[0]) == 0
