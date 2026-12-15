import numpy as np
import pytest
from scratch.m3.qa import vote_trace as vt


def test_every_class_ties_and_zero():
    x = np.eye(8, dtype=int)[1:] * 3
    assert vt.tally(x).tolist() == list(range(1, 8))
    assert vt.tally(np.vstack([x[1] + x[2], x[0] * 0])).tolist() == [0, 0]
    assert vt.tally(x[:0]).shape == (0,)
    for bad in (x.astype(float), x[0], x[:, 1:], -x, np.ones((1, 8), int)):
        with pytest.raises(ValueError):
            vt.tally(bad)


def test_target_rays():
    camera = (
        1,
        "img",
        np.zeros(3),
        np.eye(3),
        np.array([[8.0, 0.0, 8.5], [0.0, 8.0, 8.5], [0.0, 0.0, 1.0]]),
        np.zeros(5),
        np.array([17, 17]),
    )
    tri = np.array([[[-0.25, -0.25, 1.0], [0.25, -0.25, 1.0], [0.0, 0.25, 1.0]]])
    ids = vt.target_pixels(tri, camera, [17, 17])
    assert len(ids) < 289 and 8 * 17 + 8 in ids
    np.testing.assert_allclose(
        vt.rays(camera, [17, 17], np.array([8 * 17 + 8])), [[0.0, 0.0, 1.0]]
    )
    assert len(vt.target_pixels(-tri, camera, [17, 17])) == 0
    assert np.array_equal(
        vt.target_pixels(np.repeat(tri, 2, axis=0), camera, [17, 17]), ids
    )
    tri[0, 0, 2] = -1
    assert len(vt.target_pixels(tri, camera, [17, 17])) == 289


def test_binding():
    x = dict(
        class_weight=np.eye(8, dtype=np.float32)[1:],
        geometry_view_count=np.ones(7, int),
    )
    ref = dict(x, direct_label_id=np.arange(1, 8))
    vt.check_result(x, ref)
    for k in ref:
        with pytest.raises(ValueError):
            vt.check_result(x, {**ref, k: ref[k] + 1})
