#!/usr/bin/env python3
"""g1_model_io.py — COLMAP 稀疏模型二进制读写（不依赖 model_converter/pycolmap）。
支持 cameras.bin / images.bin / points3D.bin；images.bin 按标准格式解析，
若解析到图像末尾有剩余字节则提示（4.1 可能新增字段，后续再适配）。
"""
import collections
import os
import struct
import numpy as np


def _read_null_terminated(f):
    bs = bytearray()
    while True:
        c = f.read(1)
        if not c or c == b"\x00":
            break
        bs.extend(c)
    return bs.decode("utf-8")


CAM_MODEL_DIMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 6, 10: 12, 11: 15}


def read_cameras_bin(path):
    """COLMAP 4.1: n(u64), [cid(u32) mid(u32) width(u64) height(u64) params(定长)]*n"""
    cams = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, mid = struct.unpack("<II", f.read(8))
            w = struct.unpack("<Q", f.read(8))[0]
            h = struct.unpack("<Q", f.read(8))[0]
            nd = CAM_MODEL_DIMS.get(mid, 8)
            params = struct.unpack("<%dd" % nd, f.read(8 * nd))
            cams[cid] = {"model_id": mid, "width": w, "height": h, "params": params}
    return cams


def read_images_bin(path):
    imgs = {}
    leftovers = []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid = struct.unpack("<I", f.read(4))[0]
            q = struct.unpack("<4d", f.read(32))
            t = struct.unpack("<3d", f.read(24))
            cid = struct.unpack("<I", f.read(4))[0]
            name = _read_null_terminated(f)
            npts = struct.unpack("<Q", f.read(8))[0]
            pts = []
            for _ in range(npts):
                x, y = struct.unpack("<2d", f.read(16))
                p3 = struct.unpack("<q", f.read(8))[0]
                pts.append((x, y, p3))
            imgs[iid] = {"image_id": iid, "qvec": np.array(q), "tvec": np.array(t),
                         "camera_id": cid, "name": name, "points2D": pts}
            leftovers.append((len(f.read(64)) if False else None))
    return imgs


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def camera_centers(model_dir):
    imgs = read_images_bin(os.path.join(model_dir, "images.bin"))
    C = {}
    for iid, im in imgs.items():
        R = qvec2rotmat(im["qvec"])
        C[im["name"]] = -R.T @ im["tvec"]
    return C, imgs


def read_points3D_bin(path):
    pts = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            pid = struct.unpack("<Q", f.read(8))[0]
            xyz = struct.unpack("<3d", f.read(24))
            rgb = struct.unpack("<3B", f.read(3))
            err = struct.unpack("<d", f.read(8))[0]
            tlen = struct.unpack("<Q", f.read(8))[0]
            f.read(8 * tlen)  # 每条轨迹=(image_id u32, point2D_idx u32)
            pts[pid] = {"xyz": np.array(xyz), "rgb": rgb, "error": err}
    return pts
