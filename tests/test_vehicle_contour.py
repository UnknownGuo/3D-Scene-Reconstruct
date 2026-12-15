import json
from pathlib import Path
import numpy as np
import pytest
from scratch.m4.vehicle import contour


def config():
    return json.loads(Path(contour.__file__).with_suffix(".json").read_text())


def test_contour_box_constraints_and_no_change():
    start = np.array([0.0, 0.0, 0.0, 1.0])
    lo = np.array([-0.11, -0.05, -0.01, 0.98])
    hi = np.array([0.03, 0.07, 0.02, 1.04])

    def objective(x):
        return -np.linalg.norm(x - [0.12, -0.1, 0.05, 0.8])

    best, report = contour.search(objective, start, lo, hi, config())
    np.testing.assert_allclose(best, [0.03, -0.05, 0.02, 0.98])
    assert report["after"] > report["before"]
    flat, _ = contour.search(lambda x: 1.0, start, lo, hi, config())
    np.testing.assert_array_equal(flat, start)
    with pytest.raises(ValueError):
        contour.search(objective, start, hi, lo, config())


def test_silhouette_does_not_mix_views_or_lose_empty_predictions():
    class Array:
        def numpy(self):
            return np.array([True, True, False, False, False])

    class Test:
        def test_occlusions(self, rays, nthreads):
            np.testing.assert_allclose(rays[:, :3], np.zeros((5, 3)))
            np.testing.assert_allclose(rays[:, 3:], np.tile([0.0, -2.0, 0.0], (5, 1)))
            return Array()

    mat = np.array(
        [
            [0.0, -2.0, 0.0, 2.0],
            [2.0, 0.0, 0.0, 3.0],
            [0.0, 0.0, 2.0, 4.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    rays = np.tile([2.0, 3.0, 4.0, 1.0, 0.0, 0.0], (5, 1))
    result = contour.score_cast(
        (rays, np.array([1, 0, 1, 0, 1], bool), np.array([0, 3])), Test(), mat
    )
    np.testing.assert_allclose(result, [1 / 3, 0])


def test_fit_images_not_heldout_and_not_truncated():
    for gi in (5, 10):
        with pytest.raises(ValueError, match="held-out"):
            contour.samples([((gi,), {})], config())
    with pytest.raises(ValueError, match="truncated"):
        contour.samples(
            [((9, np.array([30, 40])), dict(scale=2, pos=np.array([[0, 0], [2, 3]])))],
            config(),
        )
