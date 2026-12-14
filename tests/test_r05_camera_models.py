#!/usr/bin/env python3
"""R05: COLMAP camera models, distortion and per-image projection."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
import colmap_io as cio  # noqa: E402


def _cam(name, mid, params):
    return {"model": name, "model_id": mid, "params": tuple(float(v) for v in params),
            "width": 640, "height": 480, "camera_id": 1}


def test_radial_layout():
    # (f, cx, cy, k1, k2) — the review's exact fixture.
    cam = _cam("RADIAL", 3, (1000, 320, 240, -0.05, 0.01))
    K = cio.K_from_camera(cam)
    assert np.allclose(K, [[1000, 0, 320], [0, 1000, 240], [0, 0, 1]]), K
    D = cio.D_from_camera(cam)
    assert np.allclose(D[:2], [-0.05, 0.01]), D
    print("PASS radial_layout", K[0, 0], K[1, 1], D.tolist())


def test_distorted_projection_matches_independent_formula():
    p = (900.0, 910.0, 300.0, 200.0, 0.01, -0.02, 0.001, 0.002)
    cam = _cam("OPENCV", 4, p)
    x, y = 0.6, -0.4
    r2 = x * x + y * y
    rad = 1 + p[4] * r2 + p[5] * r2 * r2
    xd = x * rad + 2 * p[6] * x * y + p[7] * (r2 + 2 * x * x)
    yd = y * rad + p[6] * (r2 + 2 * y * y) + 2 * p[7] * x * y
    want = np.array([p[0] * xd + p[2], p[1] * yd + p[3]])
    # A point at depth 1 with that normalized coordinate.
    R = np.eye(3); t = np.zeros(3)
    model = cio.ColmapModel("synthetic", {1: {"image_id": 1, "qvec": np.array([1., 0, 0, 0]),
                                              "tvec": t, "camera_id": 1, "name": "a.jpg",
                                              "points2D": []}}, {1: cam}, {})
    uv, z = model.project("a.jpg", np.array([[x, y, 1.0]]))
    assert np.allclose(uv[0], want, atol=1e-9), (uv, want)
    back = model.unproject("a.jpg", uv, z)
    assert np.allclose(back[0], [x, y, 1.0], atol=1e-8), back
    print("PASS opencv_distortion", uv.tolist())


def test_per_image_camera():
    cams = {1: _cam("PINHOLE", 1, (800, 800, 300, 200)),
            2: _cam("PINHOLE", 1, (1200, 1200, 350, 250))}
    images = {
        1: {"image_id": 1, "qvec": np.array([1., 0, 0, 0]), "tvec": np.zeros(3),
            "camera_id": 1, "name": "a.jpg", "points2D": []},
        2: {"image_id": 2, "qvec": np.array([1., 0, 0, 0]), "tvec": np.zeros(3),
            "camera_id": 2, "name": "b.jpg", "points2D": []},
    }
    m = cio.ColmapModel("synthetic", images, cams, {})
    uva, _ = m.project("a.jpg", np.array([[0., 0., 1.]]))
    uvb, _ = m.project("b.jpg", np.array([[0., 0., 1.]]))
    assert np.allclose(uva, [[300, 200]]) and np.allclose(uvb, [[350, 250]])
    print("PASS per_image_camera", uva.tolist(), uvb.tolist())


def test_unsupported_model_rejected():
    cam = _cam("THIN_PRISM_FISHEYE", 10, [800, 800, 320, 240, 0.1, 0.2, 0.01, 0.02,
                                          0.001, 0.002, 0.0001, 0.0002])
    try:
        cio.distort_normalized(cam, np.array([0.1]), np.array([0.1]))
    except NotImplementedError as e:
        assert "THIN_PRISM_FISHEYE" in str(e)
        print("PASS unsupported_rejected")
    else:
        raise AssertionError("unsupported camera model fell back to pinhole")


def test_fisheye_roundtrip():
    cam = _cam("OPENCV_FISHEYE", 5, (700, 700, 320, 240, 0.05, -0.01, 0.002, -0.001))
    x = np.array([0.8, -0.3]); y = np.array([0.4, 0.2])
    xd, yd = cio.distort_normalized(cam, x, y)
    xu, yu = cio.undistort_normalized(cam, xd, yd)
    assert np.allclose(xu, x, atol=1e-7) and np.allclose(yu, y, atol=1e-7), (xu, x)
    print("PASS fisheye_roundtrip")


if __name__ == "__main__":
    test_radial_layout()
    test_distorted_projection_matches_independent_formula()
    test_per_image_camera()
    test_unsupported_model_rejected()
    test_fisheye_roundtrip()
    print("ALL_PASS")
