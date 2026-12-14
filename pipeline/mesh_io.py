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
            rows = []
            cols = []
            list_props = [p for p in elem["props"] if p[0] == "list"]
            if not list_props:
                raise ValueError("face element has no index list")
            for _ in range(elem["count"]):
                line = f.readline()
                if not line:
                    raise ValueError("truncated face block")
                p = line.split()
                if not p:
                    raise ValueError("empty face line")
                n = int(p[0])
                supplied = len(p) - 1
                if supplied < n:
                    raise ValueError(f"face declares {n} indices but supplies {supplied}")
                if n != 3:
                    raise ValueError("mesh contains non-triangular faces")
                rows.append([int(v) for v in p[1:1 + n]])
                extra = p[1 + n:]
                # Face RGB in ASCII appears after the index list.
                scalar_names = [q[2] for q in elem["props"] if q[0] == "scalar"]
                if all(k in scalar_names for k in ("red", "green", "blue")):
                    pos = {name: i for i, name in enumerate(scalar_names)}
                    if len(extra) >= len(scalar_names):
                        cols.append([int(extra[pos[k]]) for k in ("red", "green", "blue")])
            faces = np.asarray(rows, dtype=np.int64)
            if cols and len(cols) == len(rows):
                face_colors = np.asarray(cols, dtype=np.uint8)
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
            rows = []
            cols = []
            scalar_names = [p[2] for p in elem["props"] if p[0] == "scalar"]
            index_prop = None
            for p in elem["props"]:
                if p[0] == "list":
                    index_prop = p
                    break
            if index_prop is None:
                raise ValueError("face element must contain an index list")
            ntyp = _LIST_TYPES.get(index_prop[1])
            ityp = _TYPES.get(index_prop[2])
            if ntyp is None or ityp is None:
                raise ValueError("unsupported face list types")
            nsz = struct.calcsize(endian + ntyp)
            isz = struct.calcsize(endian + ityp)
            scalar_sizes = []
            for p in elem["props"]:
                if p[0] == "scalar":
                    typ = _TYPES.get(p[1])
                    if typ is None:
                        raise ValueError(f"unsupported face scalar type: {p[1]}")
                    scalar_sizes.append((p[2], struct.calcsize(endian + typ)))
            for _ in range(elem["count"]):
                raw = f.read(nsz)
                if len(raw) != nsz:
                    raise ValueError("truncated face block")
                n = struct.unpack(endian + ntyp, raw)[0]
                if n != 3:
                    raise ValueError("mesh contains non-triangular faces")
                raw = f.read(isz * n)
                if len(raw) != isz * n:
                    raise ValueError("truncated face indices")
                idx = struct.unpack(endian + ityp * n, raw)
                rows.append(list(idx))
                # Skip every declared trailing property so the stream stays aligned.
                extra = {}
                for name, size in scalar_sizes:
                    raw = f.read(size)
                    if len(raw) != size:
                        raise ValueError("truncated face property")
                    extra[name] = struct.unpack(endian + {1: "B", 2: "H", 4: "I", 8: "Q"}.get(
                        size, "B"), raw)[0] if size in (1, 2, 4, 8) else raw
                if all(k in extra for k in ("red", "green", "blue")):
                    cols.append([int(extra["red"]), int(extra["green"]), int(extra["blue"])])
            faces = np.asarray(rows, dtype=np.int64)
            if cols and len(cols) == len(rows):
                face_colors = np.asarray(cols, dtype=np.uint8)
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
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    degenerate = int((area <= 1e-12).sum())
    if degenerate and not allow_degenerate:
        raise ValueError(f"mesh contains {degenerate} degenerate faces")
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    e.sort(axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    non_manifold = int((counts > 2).sum())
    return {"vertices": verts, "faces": faces.astype(np.int64), "colors": colors,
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
