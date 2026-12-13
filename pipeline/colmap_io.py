#!/usr/bin/env python3
"""COLMAP sparse model I/O and pinhole projection helpers.

The model is the single source of camera geometry for the stage-1 pipeline.
Coordinates follow COLMAP/this project:
    x_cam = R_wc @ x_world + t
    C     = -R_wc.T @ t
    d_world = d_cam @ R_wc          (row-vector direction)
"""
import os
import struct

import numpy as np

# model_id -> (name, number of params)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
    11: ("FULL_OPENCV_EXTRA", 16),
}

# COLMAP has used both 8-byte and 4-byte width/height fields.  The readers
# stream sequentially and detect the layout from the first camera record.
_BIN_CAM_HEAD = struct.Struct("<II")


def _read_cstr(f):
    out = bytearray()
    while True:
        b = f.read(1)
        if not b or b == b"\x00":
            break
        out.extend(b)
    return out.decode("utf-8")


def qvec2rotmat(q):
    w, x, y, z = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _read_cameras_bin(path):
    cams = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, mid = _BIN_CAM_HEAD.unpack(f.read(8))
            if mid not in CAMERA_MODELS:
                raise ValueError(f"unknown COLMAP camera model_id={mid} (camera {cid})")
            name, nd = CAMERA_MODELS[mid]
            # COLMAP 3.9/3.12 writes uint64 width/height; 4.x schema also.
            w = struct.unpack("<Q", f.read(8))[0]
            h = struct.unpack("<Q", f.read(8))[0]
            params = struct.unpack("<%dd" % nd, f.read(8 * nd))
            cams[cid] = {"camera_id": cid, "model_id": mid, "model": name,
                         "width": int(w), "height": int(h), "params": tuple(params)}
    return cams


def _read_cameras_txt(path):
    cams = {}
    for line in open(path, "r", encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        cid = int(p[0])
        token = p[1]
        if token.isdigit():
            mid = int(token)
        else:
            matches = [k for k, (name, _) in CAMERA_MODELS.items() if name == token]
            if not matches:
                raise ValueError(f"unknown COLMAP camera model '{token}' (camera {cid})")
            mid = matches[0]
        if mid not in CAMERA_MODELS:
            raise ValueError(f"unknown COLMAP camera model_id={mid} (camera {cid})")
        name, nd = CAMERA_MODELS[mid]
        w, h = int(p[2]), int(p[3])
        params = tuple(float(v) for v in p[4:4 + nd])
        if len(params) != nd:
            raise ValueError(f"camera {cid} ({name}) expects {nd} params, got {len(params)}")
        cams[cid] = {"camera_id": cid, "model_id": mid, "model": name,
                     "width": w, "height": h, "params": params}
    return cams


def _read_images_bin(path):
    imgs = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid = struct.unpack("<I", f.read(4))[0]
            q = struct.unpack("<4d", f.read(32))
            t = struct.unpack("<3d", f.read(24))
            cid = struct.unpack("<I", f.read(4))[0]
            name = _read_cstr(f)
            npts = struct.unpack("<Q", f.read(8))[0]
            pts = []
            for _ in range(npts):
                x, y = struct.unpack("<2d", f.read(16))
                p3 = struct.unpack("<q", f.read(8))[0]
                pts.append((x, y, p3))
            imgs[iid] = {"image_id": iid, "qvec": np.array(q, np.float64),
                         "tvec": np.array(t, np.float64), "camera_id": cid,
                         "name": name, "points2D": pts}
    return imgs


def _read_images_txt(path):
    imgs = {}
    lines = [l.rstrip("\n") for l in open(path, "r", encoding="utf-8")]
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("#"):
            i += 1
            continue
        p = line.split()
        if len(p) < 10:
            raise ValueError(f"bad images.txt record at line {i + 1}")
        iid = int(p[0])
        imgs[iid] = {"image_id": iid, "qvec": np.array([float(v) for v in p[1:5]]),
                     "tvec": np.array([float(v) for v in p[5:8]]),
                     "camera_id": int(p[8]), "name": p[9], "points2D": []}
        # The next non-comment line is the POINTS2D record, possibly empty.
        if i + 1 < len(lines) and not lines[i + 1].startswith("#"):
            pts = lines[i + 1].split()
            for j in range(0, len(pts) - 2, 3):
                imgs[iid]["points2D"].append((float(pts[j]), float(pts[j + 1]), int(pts[j + 2])))
        i += 2
    return imgs


def _read_points3D_bin(path):
    pts = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            pid = struct.unpack("<Q", f.read(8))[0]
            xyz = struct.unpack("<3d", f.read(24))
            rgb = struct.unpack("<3B", f.read(3))
            err = struct.unpack("<d", f.read(8))[0]
            tlen = struct.unpack("<Q", f.read(8))[0]
            f.read(8 * tlen)
            pts[pid] = {"point3D_id": pid, "xyz": np.array(xyz), "rgb": rgb, "error": err}
    return pts


def _read_points3D_txt(path):
    pts = {}
    for line in open(path, "r", encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        pid = int(p[0])
        pts[pid] = {"point3D_id": pid,
                    "xyz": np.array([float(v) for v in p[1:4]]),
                    "rgb": tuple(int(v) for v in p[4:7]),
                    "error": float(p[7])}
    return pts


def K_from_camera(camera):
    """Return a 3x3 pinhole K for supported COLMAP models."""
    name = camera["model"]
    p = camera["params"]
    if name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE"):
        f, cx, cy = p[0], p[1], p[2]
        return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], np.float64)
    if name in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV",
                "FULL_OPENCV_EXTRA", "FOV", "RADIAL", "RADIAL_FISHEYE",
                "THIN_PRISM_FISHEYE"):
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
    raise ValueError(f"unsupported camera model: {name}")


def D_from_camera(camera):
    name = camera["model"]
    p = camera["params"]
    if name == "OPENCV":
        return np.array(p[4:8], np.float64)
    if name in ("SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        return np.array([p[3], 0.0, 0.0, 0.0], np.float64)
    if name in ("FULL_OPENCV", "FULL_OPENCV_EXTRA", "THIN_PRISM_FISHEYE"):
        # k1,k2,p1,p2 are the first four distortion params in COLMAP's order.
        return np.array(p[4:8], np.float64)
    return np.zeros(4, np.float64)


class ColmapModel:
    def __init__(self, path, images, cameras, points3D):
        self.path = os.path.abspath(path)
        self.images = images
        self.cameras = cameras
        self.points3D = points3D
        self.by_name = {im["name"]: im for im in images.values()}

    @classmethod
    def load(cls, model_dir):
        d = os.path.abspath(model_dir)
        if os.path.exists(os.path.join(d, "images.bin")):
            images = _read_images_bin(os.path.join(d, "images.bin"))
            cameras = _read_cameras_bin(os.path.join(d, "cameras.bin"))
            points = _read_points3D_bin(os.path.join(d, "points3D.bin"))
        elif os.path.exists(os.path.join(d, "images.txt")):
            images = _read_images_txt(os.path.join(d, "images.txt"))
            cameras = _read_cameras_txt(os.path.join(d, "cameras.txt"))
            points = _read_points3D_txt(os.path.join(d, "points3D.txt"))
        else:
            raise FileNotFoundError(f"no COLMAP model in {d}")
        return cls(d, images, cameras, points)

    def camera_for_image(self, image):
        if isinstance(image, str):
            image = self.by_name[image]
        return self.cameras[int(image["camera_id"])]

    def pose(self, image):
        if isinstance(image, str):
            image = self.by_name[image]
        R = qvec2rotmat(image["qvec"])
        t = np.asarray(image["tvec"], np.float64)
        C = -R.T @ t
        return R, t, C

    def project(self, image, X):
        """Project world points (N,3); returns uv, depth."""
        R, t, _ = self.pose(image)
        X = np.asarray(X, np.float64).reshape(-1, 3)
        xc = (R @ X.T).T + t
        z = xc[:, 2]
        K = K_from_camera(self.camera_for_image(image))
        uv = (xc[:, :2] / z[:, None]) @ K[:2, :2].T + K[:2, 2]
        return uv, z

    def unproject(self, image, uv, depth):
        """Back-project pixels with a positive depth into world coordinates."""
        R, t, _ = self.pose(image)
        K = K_from_camera(self.camera_for_image(image))
        uv = np.asarray(uv, np.float64).reshape(-1, 2)
        d = np.asarray(depth, np.float64).reshape(-1)
        xn = (uv - K[:2, 2]) @ np.linalg.inv(K[:2, :2]).T
        xc = np.column_stack([xn * d[:, None], d])
        return (xc - t) @ R


def read_model(model_dir):
    return ColmapModel.load(model_dir)


def camera_for_image(model, image):
    return model.camera_for_image(image)


def project(model, image, X):
    return model.project(image, X)


def unproject(model, image, uv, depth):
    return model.unproject(image, uv, depth)
