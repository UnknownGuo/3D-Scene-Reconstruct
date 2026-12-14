#!/usr/bin/env python3
"""R06: colored / extra-property PLY parsing and strict rejection."""
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
import mesh_io  # noqa: E402

VERTS = [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (0, 0, 5)]
FACES = [[0, 1, 2], [0, 2, 3], [0, 1, 4]]
FACE_COLORS = [[10, 20, 30], [40, 50, 60], [70, 80, 90]]


def _write_binary_facecolor(path, extra_scalar=False, nan_vertex=False):
    lines = ["ply", "format binary_little_endian 1.0",
             "element vertex %d" % len(VERTS),
             "property float x", "property float y", "property float z",
             "element face %d" % len(FACES),
             "property list uchar int vertex_indices"]
    if extra_scalar:
        lines.append("property uchar face_quality")
    lines += ["property uchar red", "property uchar green", "property uchar blue",
              "end_header"]
    out = bytearray(("\n".join(lines) + "\n").encode("ascii"))
    for i, v in enumerate(VERTS):
        vals = list(v)
        if nan_vertex and i == 0:
            vals[0] = float("nan")
        out += struct.pack("<3f", *vals)
    for f, rgb in zip(FACES, FACE_COLORS):
        out += struct.pack("<B3i", 3, *f)
        if extra_scalar:
            out += struct.pack("<B", 7)
        out += struct.pack("<3B", *rgb)
    Path(path).write_bytes(bytes(out))


def test_colored_binary_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fc.ply"
        _write_binary_facecolor(p)
        m = mesh_io.load_mesh(p)
        assert np.array_equal(m["faces"], np.asarray(FACES)), m["faces"]
        assert m["face_colors"] is not None
        assert np.array_equal(m["face_colors"], np.asarray(FACE_COLORS, np.uint8)), \
            m["face_colors"]
        print("PASS facecolor_binary", m["face_colors"].tolist())


def test_extra_face_property_skipped():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.ply"
        _write_binary_facecolor(p, extra_scalar=True)
        m = mesh_io.load_mesh(p)
        assert np.array_equal(m["face_colors"], np.asarray(FACE_COLORS, np.uint8)), \
            m["face_colors"]
        print("PASS extra_property_aligned")


def test_declared_four_supplied_three_rejected():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bad_ascii.ply"
        p.write_text("ply\nformat ascii 1.0\n"
                     "element vertex 3\nproperty float x\nproperty float y\n"
                     "property float z\nelement face 1\n"
                     "property list uchar int vertex_indices\nend_header\n"
                     "0 0 0\n1 0 0\n0 1 0\n4 0 1 2\n", encoding="ascii")
        try:
            mesh_io.load_mesh(p)
        except ValueError as e:
            assert "declares 4 indices" in str(e) or "non-triangular" in str(e), e
            print("PASS declared_four_rejected", str(e)[:50])
        else:
            raise AssertionError("4-index face with 3 indices accepted")


def test_non_manifold_edge_counted():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "nm.ply"
        verts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)]
        faces = [[0, 1, 2], [1, 0, 3], [0, 1, 4]]
        _write_ascii(p, verts, faces)
        m = mesh_io.load_mesh(p)
        assert m["non_manifold_edges"] == 1, m
        assert mesh_io.mesh_stats(m)["non_manifold_edges"] == 1
        print("PASS non_manifold_counted")


def _write_ascii(path, verts, faces):
    lines = ["ply", "format ascii 1.0", "element vertex %d" % len(verts),
             "property float x", "property float y", "property float z",
             "element face %d" % len(faces),
             "property list uchar int vertex_indices", "end_header"]
    for v in verts:
        lines.append(" ".join(str(x) for x in v))
    for f in faces:
        lines.append("%d " % len(f) + " ".join(str(x) for x in f))
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")


def test_non_finite_vertex_rejected():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "nan.ply"
        _write_binary_facecolor(p, nan_vertex=True)
        try:
            mesh_io.load_mesh(p)
        except ValueError as e:
            assert "non-finite" in str(e), e
            print("PASS nan_rejected")
        else:
            raise AssertionError("NaN vertex accepted")


def test_truncated_binary_rejected():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "trunc.ply"
        _write_binary_facecolor(p)
        raw = p.read_bytes()
        p.write_bytes(raw[:-5])
        try:
            mesh_io.load_mesh(p)
        except ValueError as e:
            print("PASS truncated_rejected", str(e)[:50])
        else:
            raise AssertionError("truncated PLY accepted")


if __name__ == "__main__":
    test_colored_binary_roundtrip()
    test_extra_face_property_skipped()
    test_declared_four_supplied_three_rejected()
    test_non_manifold_edge_counted()
    test_non_finite_vertex_rejected()
    test_truncated_binary_rejected()
    print("ALL_PASS")
