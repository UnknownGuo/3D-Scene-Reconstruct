#!/usr/bin/env python3
"""T04 regression: COLMAP model I/O, camera intrinsics, project/unproject."""
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
import colmap_io as cio  # noqa: E402


def _write_bin_model(root, model_id=1, params=(1000.0, 1001.0, 320.0, 240.0),
                     q=(1.0, 0.0, 0.0, 0.0), t=(0.0, 0.0, 0.0),
                     name="frame_0001.jpg", width=640, height=480):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<II", 1, model_id))
        f.write(struct.pack("<Q", width))
        f.write(struct.pack("<Q", height))
        f.write(struct.pack("<%dd" % len(params), *params))
    with (root / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<I", 7))
        f.write(struct.pack("<4d", *q))
        f.write(struct.pack("<3d", *t))
        f.write(struct.pack("<I", 1))
        f.write(name.encode() + b"\x00")
        f.write(struct.pack("<Q", 0))
    with (root / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", 0))


def test_bin_pinhole_and_projection():
    with tempfile.TemporaryDirectory() as td:
        _write_bin_model(td)
        m = cio.ColmapModel.load(td)
        cam = m.camera_for_image("frame_0001.jpg")
        assert cam["model"] == "PINHOLE"
        assert cam["width"] == 640 and cam["height"] == 480
        K = cio.K_from_camera(cam)
        assert np.allclose(K, [[1000, 0, 320], [0, 1001, 240], [0, 0, 1]])
        R, t, C = m.pose("frame_0001.jpg")
        assert np.allclose(R, np.eye(3)) and np.allclose(C, 0)
        uv, z = m.project("frame_0001.jpg", np.array([[0.0, 0.0, 5.0]]))
        assert np.allclose(uv, [[320, 240]]) and np.allclose(z, 5)
        X = m.unproject("frame_0001.jpg", uv, z)
        assert np.allclose(X, [[0, 0, 5]], atol=1e-8)
        print("PASS bin_pinhole", uv.tolist(), X.tolist())


def test_nonidentity_pose_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        # 90 degrees about z, translation (1,2,3)
        s = np.sqrt(0.5)
        q = (s, 0.0, 0.0, s)
        _write_bin_model(td, q=q, t=(1.0, 2.0, 3.0))
        m = cio.ColmapModel.load(td)
        R, t, C = m.pose("frame_0001.jpg")
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert abs(np.linalg.det(R) - 1.0) < 1e-12
        assert np.allclose(C, -R.T @ np.array([1.0, 2.0, 3.0]))
        # A point 5 m in front of the camera must land at the principal point.
        X = C + R.T @ np.array([0.0, 0.0, 5.0])
        uv, z = m.project("frame_0001.jpg", X[None, :])
        assert np.allclose(uv, [[320, 240]], atol=1e-7), uv
        back = m.unproject("frame_0001.jpg", uv, z)
        assert np.allclose(back, X[None, :], atol=1e-8), (back, X)
        print("PASS nonidentity_pose", C.tolist(), uv.tolist())


def test_opencv_and_unknown_model():
    with tempfile.TemporaryDirectory() as td:
        p = (900.0, 910.0, 300.0, 200.0, 0.01, -0.02, 0.001, 0.002)
        _write_bin_model(td, model_id=4, params=p)
        m = cio.ColmapModel.load(td)
        cam = m.camera_for_image("frame_0001.jpg")
        assert cam["model"] == "OPENCV"
        D = cio.D_from_camera(cam)
        assert np.allclose(D, p[4:8])
        print("PASS opencv", D.tolist())
    with tempfile.TemporaryDirectory() as td:
        _write_bin_model(td, model_id=99, params=(1.0, 2.0, 3.0))
        try:
            cio.ColmapModel.load(td)
        except ValueError as e:
            assert "unknown COLMAP camera model" in str(e)
            print("PASS unknown_model_rejected")
        else:
            raise AssertionError("unknown camera model was accepted")


def test_txt_model():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "cameras.txt").write_text(
            "1 SIMPLE_PINHOLE 640 480 500 320 240\n", encoding="utf-8")
        (root / "images.txt").write_text(
            "# comment\n"
            "1 1 0 0 0 0 0 0 1 frame_0001.jpg\n"
            "\n"
            "\n", encoding="utf-8")
        (root / "points3D.txt").write_text("# empty\n", encoding="utf-8")
        m = cio.ColmapModel.load(td)
        cam = m.camera_for_image("frame_0001.jpg")
        assert cam["model"] == "SIMPLE_PINHOLE"
        assert np.allclose(cio.K_from_camera(cam), [[500, 0, 320], [0, 500, 240], [0, 0, 1]])
        print("PASS txt_model")


if __name__ == "__main__":
    test_bin_pinhole_and_projection()
    test_nonidentity_pose_roundtrip()
    test_opencv_and_unknown_model()
    test_txt_model()
    print("ALL_PASS")
