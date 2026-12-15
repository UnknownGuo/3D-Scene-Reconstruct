from pathlib import Path
import json

import numpy as np
import pytest

from scratch.m4.vehicle import ownership as mod


def test_islands_need_real_edges_and_closed_two_sided_ring():
    f = np.array(
        [
            [0, 1, 2],
            [2, 1, 3],
            [0, 1, 4],
            [1, 3, 4],
            [3, 2, 4],
            [2, 0, 4],
            [2, 5, 6],
            [1, 2, 7],
        ]
    )
    assert list(mod.islands(f, range(6), [1, 0])) == [([0, 1], [2, 3, 4, 5], True)]
    assert not list(mod.islands(f, range(8), [0, 1]))[0][2]
    rows = list(mod.islands(f, range(7), [0, 1, 6]))
    assert len(rows) == 2 and rows[0][2] and not rows[1][2]


def test_ownership_is_inferred_and_conflict_vetoes_it():
    opt = json.loads(Path(mod.__file__).with_suffix(".json").read_text())
    q = {0: dict(pro=[1, 2, 3], span_deg=30, contra=[])}

    def check(n=2, ok=True, area=0.01, closed=True):
        return mod.verdict([0], [1, 2, 3], closed, area, 0.3, n, ok, q, opt)

    assert check()["source"] == "multi_view_and_ring" and not check()["reasons"]
    q[0]["span_deg"] = 2
    assert (
        check()["reasons"]
        and check(3)["source"] == "ring_only"
        and not check(3)["reasons"]
    )
    assert (
        check(3, False)["reasons"]
        and check(3, area=0.2)["reasons"]
        and check(3, closed=False)["reasons"]
    )
    q[0]["contra"].append(4)
    assert "mask_conflict" in check(3)["reasons"]


def test_full_mask_does_not_credit_hidden_faces():
    v = np.array(
        [
            [-0.6, -0.6, 3],
            [0.6, -0.6, 3],
            [0, 0.6, 3],
            [-1, -1, 5],
            [1, -1, 5],
            [0, 1, 5],
        ]
    )
    f = np.arange(6).reshape(2, 3)
    scene = mod.scene(v, f)
    mat = np.array([[10.0, 0, 5], [0, 10.0, 5], [0, 0, 1.0]])
    cam = (7, None, np.zeros(3), np.eye(3), mat, None, np.array([10, 10]))
    data = dict(scale=np.ones(2), pos=np.indices((10, 10)).reshape(2, -1).T)
    report = mod.samples(scene, v, f, [0, 1], [(cam, data)])
    assert (
        report[0]["pro"] == [7] and report[1]["miss"] == [7] and not report[1]["contra"]
    )
    partial = mod.samples(
        scene, v, f, [0, 1], [(cam, dict(data, pos=np.array([[1, 1]])))]
    )
    assert partial[0]["contra"] == [7] and not partial[1]["contra"]
    for gi in [5, 10]:
        with pytest.raises(ValueError, match="held-out"):
            mod.samples(scene, v, f, [0], [((gi, *cam[1:]), data)])
    with pytest.raises(ValueError, match="duplicate"):
        mod.samples(scene, v, f, [0], [(cam, data)] * 2)
