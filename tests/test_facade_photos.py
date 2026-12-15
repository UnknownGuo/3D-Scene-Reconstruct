from pathlib import Path
import json
import numpy as np
import pytest
from scratch.m4.building import photo_panels as views, photo_windows as masks

D = json.loads(Path(masks.__file__).with_suffix(".json").read_text())
P = json.loads(Path(views.__file__).with_suffix(".json").read_text())


def test_choose_different_views_before_near_duplicates():
    mat = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 0], [0, 1, 1]], bool)
    u = np.array([[1.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    qual = np.ones((4, 3))
    qual[0] *= 2.0
    order = views.select(mat, u, qual, np.ones(3) * 100, P)
    assert order == [0, 3, 2]
    assert views.select(mat, u, qual, np.ones(3), P) == []
    with pytest.raises(ValueError):
        views.select(mat, u * 2, qual, np.ones(3), P)


def test_sample_inside_and_visibility(monkeypatch):
    q = views.samples(np.array([[[0.0, 0.0, 4.0], [1.0, 0.0, 4.0], [0.0, 1.0, 4.0]]]))
    assert (
        q.shape == (1, 7, 3)
        and np.all(q[0, :, :2] > 0)
        and np.all(q[0, :, :2].sum(1) < 1)
    )
    cam = (
        2,
        "x",
        np.zeros(3),
        np.eye(3),
        np.array([[120.0, 0.0, 100.0], [0.0, 120.0, 100.0], [0.0, 0.0, 1.0]]),
        np.zeros(4),
        np.array([200, 200]),
    )
    monkeypatch.setattr(
        views.holdout, "cast", lambda rt, r: (np.array([2, 3, 2, 2, 4, 2, 2]), None)
    )
    valid, uv, cos, mpp = views.test(
        q, np.array([2]), np.array([[0.0, 0.0, 1.0]]), cam, None, P
    )
    assert list(valid[0]) == [True, False, True, True, False, True, True]
    a, size = views.upright(q[:, 0], cam, uv[valid], mpp, P)
    mapped = views.apply(uv[valid], a)
    assert (mapped >= 0).all() and (mapped < size).all()
    delta = views.apply(np.array([[110.0, 110.0], [108.0, 108.0]]), a)
    assert delta[1, 1] < delta[0, 1] and np.linalg.det(a[:, :2]) > 0
    assert delta[1, 0] == pytest.approx(delta[0, 0])


def test_camera_bbox_support_and_filter():
    proposal = {
        "boxes": np.array(
            [[10, 10, 42, 42], [11, 11, 43, 43], [81, 10, 119, 54], [2, 1, 153, 118]]
        ),
        "scores": np.array([0.5, 0.65, 0.55, 0.84]),
    }
    chosen = masks.candidates(proposal, (160, 170), np.array([[18.0, 20.0]]), D)
    assert chosen == [[11, 11, 43, 43, 0.65]]
    with pytest.raises(ValueError):
        masks.candidates(proposal, (160, 170), np.array([[170.0, 21.0]]), D)


def test_segmentation_uses_boundaries_and_quality():
    h, w = 80, 70
    target, conf, score = np.zeros((3, h, w), "f")
    m = np.zeros((h, w), bool)
    m[10:22, 44:54] = 1
    args = [target, conf, score, m, [42, 8, 56, 23, 0.42]]
    assert not masks.update(*args, 0.63, D)
    assert not target.any()
    assert masks.update(*args, 0.89, D)
    assert np.count_nonzero(target) == 120 and conf[10, 44] == pytest.approx(0.89)
    assert score[10, 44] == pytest.approx(0.42)
    assert not masks.update(*args[:3], np.ones((h, w), bool), args[-1], 0.99, D)
    assert np.count_nonzero(target) == 120
