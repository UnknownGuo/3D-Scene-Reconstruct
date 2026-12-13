#!/usr/bin/env python3
"""T09: triangular PLY loading, validation and stable digests.

This module deliberately refuses point clouds and non-triangular faces.  A
merged COLMAP point cloud (``fused.ply``) therefore cannot be passed off as a
mesh by accident.
"""
import hashlib
import json
import os
import struct

import numpy as np

_TYPES = {
    "char": "b", "int8": "b", "uchar": "B", "uint8": "B",
    "short": "h", "int16": "h", "ushort": "H", "uint16": "H",
    "int": "i", "int32": "i", "uint": "I", "uint32": "I",
    "float": "f", "float32": "f", "double": "d", "float64": "d",
}
_LIST_TYPES = {"uchar": "B", "uint8": "B", "ushort": "H", "uint16": "H",
               "int": "i", "int32": "i", "uint": "I", "uint32": "I"}


def _header(f):
    lines = []
    while True:
        raw = f.readline()
        if not raw:
            raise ValueError("PLY header ended unexpectedly")
        line = raw.decode("ascii", "replace").strip()
        lines.append(line)
        if line == "end_header":
            break
    fmt = None
    elements = []
    cur = None
    for line in lines:
        p = line.split()
        if not p:
            continue
        if p[0] == "format":
            fmt = p[1]
        elif p[0] == "element":
            cur = {"name": p[1], "count": int(p[2]), "props": []}
            elements.append(cur)
        elif p[0] == "property" and cur is not None:
            if p[1] == "list":
                cur["props"].append(("list", p[2], p[3], p[4]))
            else:
                cur["props"].append(("scalar", p[1], p[2]))
    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise ValueError(f"unsupported PLY format: {fmt}")
    return fmt, elements


def _vertex_dtype(props, endian):
    fields = []
    for prop in props:
        if prop[0] == "list":
            raise ValueError("vertex list property is not supported")
        typ = _TYPES.get(prop[1])
        if typ is None:
            raise ValueError(f"unsupported vertex type: {prop[1]}")
        fields.append((prop[2], endian + typ))
    return np.dtype(fields)


def _read_ascii(f, elements):
    verts = None
    faces = None
    for elem in elements:
        if elem["name"] == "vertex":
            rows = []
            for _ in range(elem["count"]):
                rows.append(f.readline().split())
            names = [p[2] for p in elem["props"]]
            data = np.array(rows, dtype=np.float64)
            idx = {n: i for i, n in enumerate(names)}
            verts = np.stack([data[:, idx["x"]], data[:, idx["y"]], data[:, idx["z"]]], axis=1)
            colors = None
            if all(k in idx for k in ("red", "green", "blue")):
                colors = data[:, [idx["red"], idx["green"], idx["blue"]]].astype(np.uint8)
        elif elem["name"] == "face":
            rows = []
            for _ in range(elem["count"]):
                p = f.readline().split()
                if not p:
                    raise ValueError("empty face line")
                n = int(p[0])
                rows.append([int(v) for v in p[1:1 + n]])
            if any(len(r) != 3 for r in rows):
                raise ValueError("mesh contains non-triangular faces")
            faces = np.asarray(rows, dtype=np.int64)
    return verts, faces


def _read_binary(f, elements, endian):
    verts = None
    colors = None
    faces = None
    for elem in elements:
        if elem["name"] == "vertex":
            dt = _vertex_dtype(elem["props"], endian)
            raw = f.read(dt.itemsize * elem["count"])
            arr = np.frombuffer(raw, dtype=dt, count=elem["count"])
            verts = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)
            if all(k in arr.dtype.names for k in ("red", "green", "blue")):
                colors = np.stack([arr["red"], arr["green"], arr["blue"]], axis=1).astype(np.uint8)
        elif elem["name"] == "face":
            rows = []
            for _ in range(elem["count"]):
                p = elem["props"][0]
                if p[0] != "list":
                    raise ValueError("face element must be a list")
                ntyp = _LIST_TYPES.get(p[1])
                ityp = _TYPES.get(p[2])
                if ntyp is None or ityp is None:
                    raise ValueError("unsupported face list types")
                n = struct.unpack(endian + ntyp, f.read(struct.calcsize(endian + ntyp)))[0]
                if n != 3:
                    raise ValueError("mesh contains non-triangular faces")
                idx = struct.unpack(endian + ityp * n, f.read(struct.calcsize(endian + ityp) * n))
                rows.append(list(idx))
            faces = np.asarray(rows, dtype=np.int64)
    return verts, faces, colors


def load_mesh(path, allow_degenerate=False):
    """Load a triangular PLY; reject point clouds, bad indices and degenerates."""
    with open(path, "rb") as f:
        fmt, elements = _header(f)
        if fmt == "ascii":
            verts, faces = _read_ascii(f, elements)
            colors = None
        else:
            endian = "<" if fmt == "binary_little_endian" else ">"
            verts, faces, colors = _read_binary(f, elements, endian)
    if verts is None:
        raise ValueError("PLY has no vertex element")
    if faces is None:
        raise ValueError("PLY has no face element; point clouds are not accepted as meshes")
    if len(faces) == 0:
        raise ValueError("PLY has no faces; point clouds are not accepted as meshes")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("only triangular faces are supported")
    n = len(verts)
    if faces.min() < 0 or faces.max() >= n:
        raise ValueError("face index out of range")
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    degenerate = int((area <= 1e-12).sum())
    if degenerate and not allow_degenerate:
        raise ValueError(f"mesh contains {degenerate} degenerate faces")
    return {"vertices": verts, "faces": faces.astype(np.int64), "colors": colors,
            "degenerate_faces": degenerate, "path": os.path.abspath(path)}


def mesh_digest(mesh):
    """Exact-order digest: reordering faces changes the digest."""
    h = hashlib.sha256()
    h.update(np.asarray(mesh["vertices"], np.float64).tobytes())
    h.update(np.asarray(mesh["faces"], np.int64).tobytes())
    return h.hexdigest()


def mesh_stats(mesh):
    V, F = mesh["vertices"], mesh["faces"]
    return {
        "vertices": int(len(V)),
        "faces": int(len(F)),
        "bbox_min": [float(v) for v in V.min(0)],
        "bbox_max": [float(v) for v in V.max(0)],
        "degenerate_faces": int(mesh.get("degenerate_faces", 0)),
    }


def write_manifest(path, meshes):
    """Write a mesh manifest: region -> {path, digest, vertices, faces}."""
    payload = {"meshes": {}}
    for region, mesh in meshes.items():
        payload["meshes"][region] = {
            "path": mesh["path"],
            "digest": mesh_digest(mesh),
            **mesh_stats(mesh),
        }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload
