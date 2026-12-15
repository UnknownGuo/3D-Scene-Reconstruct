import numpy as np
import pytest

from scratch.m3.refine.tokens import normalized, priority_order, shape, read
from scratch.m3.rf.solve import publish
from scratch.m3.train_workspace import digest

opt = dict(patch=16, short_side=32, dim=3)


def test_exact_canvas_and_normalization():
    dim = shape(np.array([96, 64]), opt)
    assert dim == (2, 3, 3) and shape([64, 96], opt) == (3, 2, 3)
    features = normalized(np.ones((6, 3)), dim)
    assert features.dtype == np.float16
    np.testing.assert_allclose(
        np.linalg.norm(features, axis=-1), np.ones((2, 3)), atol=0.001
    )
    with pytest.raises(ValueError):
        normalized(np.ones((11, 3)), dim)
    with pytest.raises(ValueError):
        normalized(np.zeros((6, 3)), dim)
    with pytest.raises(ValueError):
        shape([1, 1], dict(opt, short_side=15))


def test_request_order_does_not_expose_holdout():
    rows = [(1,), (2,), (9,)]
    assert priority_order(rows, [2, 2, 1]) == [(2,), (1,), (9,)]
    for q, p in [
        (rows, [5]),
        (rows + [(10,)], []),
        (rows + [(15,)], []),
        (rows + rows, []),
    ]:
        with pytest.raises(ValueError):
            priority_order(q, p)


def test_receipts_tied_to_training_camera_and_source(tmp_path):
    f = tmp_path / "3.npy"
    np.save(f, np.ones((2, 3, 3), np.float16))
    cam = (3, "f/image", np.array([96, 64]))
    publish(
        tmp_path / "3.json",
        dict(
            binding="b",
            gi=3,
            name=cam[1],
            wh=cam[-1].tolist(),
            receipt="r",
            sha256=digest(f),
        ),
    )
    assert read(tmp_path, "b", cam, "r", opt).shape == (2, 3, 3)
    with pytest.raises(ValueError):
        read(tmp_path, "b", cam, "s", opt)
    with pytest.raises(ValueError):
        read(tmp_path, "x", cam, "r", opt)
    np.save(f, np.zeros((2, 3, 3), np.float16))
    with pytest.raises(ValueError):
        read(tmp_path, "b", cam, "r", opt)
