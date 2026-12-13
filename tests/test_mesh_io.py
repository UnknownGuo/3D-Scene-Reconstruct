#!/usr/bin/env python3
"""T09 regression: triangular PLY validation and order-sensitive digest."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
import mesh_io  # noqa: E402

VERTS = [
    (10, -5, 0), (10, 5, 0), (10, 5, 5), (10, -5, 5),
    (2, -5, -2), (12, -5, -2), (12, 5, -2), (2, 5, -2),
]
FACES = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]


def _write_ply(path, verts=VERTS, faces=FACES, fmt="ascii", extra_props=True):
    path = Path(path)
    lines = ["ply", f"format {fmt} 1.0"]
    lines += ["element vertex %d" % len(verts),
              "property float x", "property float y", "property float z"]
    if extra_props:
        lines += ["property uchar red", "property uchar green", "property uchar blue"]
    lines += ["element face %d" % len(faces),
              "property list uchar int vertex_indices", "end_header"]
    if fmt == "ascii":
        for i, v in enumerate(verts):
            rgb = " 128 128 128" if extra_props else ""
            lines.append(" ".join(str(x) for x in v) + rgb)
        for f in faces:
            lines.append("%d " % len(f) + " ".join(str(x) for x in f))
        path.write_text("\n".join(lines) + "\n", encoding="ascii")
    else:
        import struct
        out = bytearray(("\n".join(lines) + "\n").encode("ascii"))
        for v in verts:
            out += struct.pack("<3f", *v)
            if extra_props:
                out += struct.pack("<3B", 128, 128, 128)
        for f in faces:
            out += struct.pack("<B3i", 3, *f)
        path.write_bytes(bytes(out))


def test_ascii_and_binary():
    with tempfile.TemporaryDirectory() as td:
        for fmt in ("ascii", "binary_little_endian"):
            p = Path(td) / (fmt + ".ply")
            _write_ply(p, fmt=fmt)
            m = mesh_io.load_mesh(p)
            assert len(m["vertices"]) == 8 and len(m["faces"]) == 4
            assert m["degenerate_faces"] == 0
            s = mesh_io.mesh_stats(m)
            assert s["vertices"] == 8 and s["faces"] == 4
            print("PASS", fmt, mesh_io.mesh_digest(m)[:12])


def test_reorder_changes_digest():
    with tempfile.TemporaryDirectory() as td:
        a = Path(td) / "a.ply"; b = Path(td) / "b.ply"
        _write_ply(a)
        _write_ply(b, faces=list(reversed(FACES)))
        da = mesh_io.mesh_digest(mesh_io.load_mesh(a))
        db = mesh_io.mesh_digest(mesh_io.load_mesh(b))
        assert da != db
        print("PASS reorder_digest")


def test_point_cloud_non_triangle_and_bad_index():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cloud.ply"
        p.write_text("ply\nformat ascii 1.0\nelement vertex 1\n"
                     "property float x\nproperty float y\nproperty float z\n"
                     "end_header\n0 0 0\n", encoding="ascii")
        try:
            mesh_io.load_mesh(p)
        except ValueError as e:
            assert "no faces" in str(e) or "point cloud" in str(e)
        else:
            raise AssertionError("point cloud accepted")
        p = Path(td) / "quad.ply"
        _write_ply(p, faces=[[0, 1, 2, 3]])
        try:
            mesh_io.load_mesh(p)
        except ValueError as e:
            assert "non-triangular" in str(e)
        else:
            raise AssertionError("quad face accepted")
        p = Path(td) / "bad.ply"
        _write_ply(p)
        txt = p.read_text().replace("0 1 2", "0 1 99", 1)
        p.write_text(txt)
        try:
            mesh_io.load_mesh(p)
        except ValueError as e:
            assert "out of range" in str(e)
        else:
            raise AssertionError("bad index accepted")
        print("PASS rejects")


def test_degenerate_rejected():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "deg.ply"
        _write_ply(p, faces=[[0, 1, 1]])
        try:
            mesh_io.load_mesh(p)
        except ValueError as e:
            assert "degenerate" in str(e)
        else:
            raise AssertionError("degenerate accepted")
        print("PASS degenerate")


if __name__ == "__main__":
    test_ascii_and_binary()
    test_reorder_changes_digest()
    test_point_cloud_non_triangle_and_bad_index()
    test_degenerate_rejected()
    print("ALL_PASS")
