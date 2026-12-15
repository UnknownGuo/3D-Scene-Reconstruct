#!/usr/bin/env python3
"""T09: triangular PLY loading, validation and stable digests.

This module deliberately refuses point clouds and non-triangular faces.  A
merged COLMAP point cloud (``fused.ply``) therefore cannot be passed off as a
mesh by accident.
"""
import hashlib
import json
import os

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
            if cur["count"] < 0 or any(e["name"] == cur["name"] for e in elements):
                raise ValueError("negative or repeated PLY element")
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


def _face_layout(props, endian):
    """A triangle has a fixed byte stride. Honour the declared scalar order."""
    fields = []
    index = None
    for i, p in enumerate(props):
        if p[0] == "list":
            if index is not None or p[3] not in ("vertex_indices", "vertex_index"):
                raise ValueError("expected exactly one face vertex index list")
            nt = _LIST_TYPES.get(p[1])
            it = _TYPES.get(p[2])
            if nt is None or it not in ("b", "B", "h", "H", "i", "I"):
                raise ValueError("unsupported face list types")
            fields.extend([("__count", endian + nt), ("__indices", endian + it, (3,))])
            index = i
        else:
            if p[1] not in _TYPES:
                raise ValueError(f"unsupported face scalar type: {p[1]}")
            fields.append((p[2], endian + _TYPES[p[1]]))
    if index is None:
        raise ValueError("face element must contain an index list")
    return np.dtype(fields), index


def _triangle_errors(vertices, faces, batch=1 << 18):
    """Same per-triangle area gate, with workspace independent of mesh size."""
    result = 0
    for start in range(0, len(faces), batch):
        tri = vertices[faces[start:start + batch]]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        result += int(np.count_nonzero(0.5 * np.linalg.norm(cross, axis=1) <= 1e-12))
    return result


def _non_manifold(faces, n):
    """Count undirected edges with more than two incident triangles."""
    if n > 1 << 32:
        edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
        edges.sort(axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        return int(np.count_nonzero(counts > 2))
    keys = np.empty((3, len(faces)), dtype=np.uint64)
    for i in range(3):
        a, b = faces[:, i], faces[:, (i + 1) % 3]
        keys[i] = np.minimum(a, b)
        keys[i] <<= 32
        keys[i] |= np.maximum(a, b).astype(np.uint64)
    flat = keys.reshape(-1)
    flat.sort()
    # Find starts of runs of 3+ equal keys, including the first and the last.
    if len(flat) < 3:
        return 0
    return int(flat[0] == flat[2]) + int(np.count_nonzero(
        (flat[1:-2] == flat[3:]) & (flat[:-3] != flat[1:-2])))


def _read_ascii(f, elements):
    verts = None
    faces = None
    face_colors = None
    colors = None
    for elem in elements:
        if elem["name"] == "vertex":
            rows = []
            for _ in range(elem["count"]):
                line = f.readline()
                if not line:
                    raise ValueError("truncated vertex block")
                rows.append(line.split())
            names = [p[2] for p in elem["props"]]
            if len(rows) != elem["count"] or any(len(r) < len(names) for r in rows):
                raise ValueError("truncated or short vertex row")
            data = np.array([r[:len(names)] for r in rows], dtype=np.float64)
            idx = {n: i for i, n in enumerate(names)}
            verts = np.stack([data[:, idx["x"]], data[:, idx["y"]], data[:, idx["z"]]], axis=1)
            colors = None
            if all(k in idx for k in ("red", "green", "blue")):
                colors = data[:, [idx["red"], idx["green"], idx["blue"]]].astype(np.uint8)
        elif elem["name"] == "face":
            dt, offset = _face_layout(elem["props"], "<")
            rows, cols = [], []
            rgb = ("red", "green", "blue")
            color_offsets = [i if i < offset else i + 3 for k in rgb
                             for i, p in enumerate(elem["props"]) if p[0] == "scalar" and p[2] == k]
            for _ in range(elem["count"]):
                values = f.readline().split()
                if len(values) <= offset:
                    raise ValueError("truncated face block")
                n = int(values[offset])
                if n != 3:
                    raise ValueError("mesh contains non-triangular faces")
                if len(values) != len(elem["props"]) + 3:
                    raise ValueError("truncated face indices or unexpected face properties")
                rows.append([int(v) for v in values[offset + 1:offset + 4]])
                if all(k in dt.names for k in rgb):
                    cols.append([int(values[i]) for i in color_offsets])
            faces = np.asarray(rows, dtype=np.int64)
            if cols:
                face_colors = np.asarray(cols, dtype=np.uint8)
        elif elem["count"]:
            raise ValueError(f"unsupported PLY element: {elem['name']}")
    return verts, faces, face_colors, colors



def _read_binary(f, elements, endian):
    verts = None
    colors = None
    faces = None
    face_colors = None
    for elem in elements:
        if elem["name"] == "vertex":
            dt = _vertex_dtype(elem["props"], endian)
            raw = f.read(dt.itemsize * elem["count"])
            if len(raw) != dt.itemsize * elem["count"]:
                raise ValueError("truncated vertex block")
            arr = np.frombuffer(raw, dtype=dt, count=elem["count"])
            verts = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)
            if all(k in arr.dtype.names for k in ("red", "green", "blue")):
                colors = np.stack([arr["red"], arr["green"], arr["blue"]], axis=1).astype(np.uint8)
        elif elem["name"] == "face":
            dt, _ = _face_layout(elem["props"], endian)
            size = dt.itemsize * elem["count"]
            raw = f.read(size)
            if len(raw) != size:
                raise ValueError("truncated face block")
            records = np.frombuffer(raw, dtype=dt, count=elem["count"])
            if (records["__count"] != 3).any():
                raise ValueError("mesh contains non-triangular faces")
            faces = records["__indices"].astype(np.int64)
            if all(k in dt.names for k in ("red", "green", "blue")):
                face_colors = np.stack([records[k] for k in ("red", "green", "blue")],
                                       axis=1).astype(np.uint8)
        elif elem["count"]:
            raise ValueError(f"unsupported PLY element: {elem['name']}")
    return verts, faces, face_colors, colors



def load_mesh(path, allow_degenerate=False):
    """Load a triangular PLY; reject point clouds, bad indices and degenerates."""
    with open(path, "rb") as f:
        fmt, elements = _header(f)
        if fmt == "ascii":
            verts, faces, face_colors, colors = _read_ascii(f, elements)
        else:
            endian = "<" if fmt == "binary_little_endian" else ">"
            verts, faces, face_colors, colors = _read_binary(f, elements, endian)
    if verts is None:
        raise ValueError("PLY has no vertex element")
    if faces is None:
        raise ValueError("PLY has no face element; point clouds are not accepted as meshes")
    if len(faces) == 0:
        raise ValueError("PLY has no faces; point clouds are not accepted as meshes")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("only triangular faces are supported")
    if not np.isfinite(verts).all():
        raise ValueError("mesh has non-finite vertex coordinates")
    n = len(verts)
    if faces.min() < 0 or faces.max() >= n:
        raise ValueError("face index out of range")
    degenerate = _triangle_errors(verts, faces)
    if degenerate and not allow_degenerate:
        raise ValueError(f"mesh contains {degenerate} degenerate faces")
    non_manifold = _non_manifold(faces, n)
    return {"vertices": verts, "faces": faces.astype(np.int64, copy=False), "colors": colors,
            "face_colors": face_colors,
            "degenerate_faces": degenerate, "non_manifold_edges": non_manifold,
            "path": os.path.abspath(path)}


def mesh_digest(mesh):
    """Exact-order digest: reordering faces or face colours changes the digest."""
    h = hashlib.sha256()
    h.update(np.asarray(mesh["vertices"], np.float64).tobytes())
    h.update(np.asarray(mesh["faces"], np.int64).tobytes())
    fc = mesh.get("face_colors")
    if fc is not None:
        h.update(np.asarray(fc, np.uint8).tobytes())
    return h.hexdigest()



def mesh_stats(mesh):
    V, F = mesh["vertices"], mesh["faces"]
    return {
        "vertices": int(len(V)),
        "faces": int(len(F)),
        "bbox_min": [float(v) for v in V.min(0)],
        "bbox_max": [float(v) for v in V.max(0)],
        "degenerate_faces": int(mesh.get("degenerate_faces", 0)),
        "non_manifold_edges": int(mesh.get("non_manifold_edges", 0)),
    }


def write_manifest(path, meshes):
    """Write a mesh manifest including the coordinate-frame contract (R02).

    Each mesh entry must state ``coordinate_frame``, ``units``, ``up_axis`` and
    ``transform`` (``{"type": "identity"}`` is the explicit no-op).  Optional
    ``checkpoints`` hold ``{"mesh": [...], "model": [...]}`` pairs for residuals.
    """
    payload = {"meshes": {}}
    for region, mesh in meshes.items():
        entry = {
            "path": mesh["path"],
            "digest": mesh_digest(mesh),
            **mesh_stats(mesh),
            "coordinate_frame": mesh.get("coordinate_frame"),
            "units": mesh.get("units"),
            "up_axis": mesh.get("up_axis"),
            "transform": mesh.get("transform", {"type": "identity"}),
        }
        if mesh.get("checkpoints"):
            entry["checkpoints"] = mesh["checkpoints"]
        payload["meshes"][region] = entry
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload
