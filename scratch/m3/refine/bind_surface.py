"""Bind original face IDs and exclude invalid triangles at both numeric precisions.

The persisted PLY is in COLMAP coordinates. The actual consumers cast the
registered positions to float32, so a second validation is necessary after
the rigid transform. No coordinate, winding or surviving colour is changed.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scratch.m3.train_workspace import digest


def invalid_faces(vertices, faces, chunk=250000):
    if (
        not np.issubdtype(faces.dtype, np.integer)
        or chunk <= 0
        or vertices.ndim != 2
        or vertices.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("invalid triangle array or index")
    bad = np.zeros(len(faces), bool)
    for start in range(0, len(faces), chunk):
        sl = slice(start, start + chunk)
        p = vertices[faces[sl]]
        finite = np.isfinite(p).all(axis=(1, 2))
        with np.errstate(invalid="ignore", over="ignore"):
            area = 0.5 * np.linalg.norm(
                np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1
            )
        bad[sl] = (~finite) | (~np.isfinite(area)) | (area <= 1e-12)
    return bad


def select(v, f, local):
    if local.shape != v.shape or local.dtype != np.float32:
        raise ValueError("local coordinates must match production precision")
    raw = invalid_faces(v.astype(float, copy=False), f)
    rounded = invalid_faces(local, f) | invalid_faces(local.astype(float), f)
    keep = ~(raw | rounded)
    if not keep.any():
        raise ValueError("no valid triangles")
    source_faces = np.flatnonzero(keep)
    used = np.zeros(len(v), bool)
    used[f[keep]] = True
    source_vertices = np.flatnonzero(used)
    lut = np.empty(len(v), np.int64)
    lut[source_vertices] = np.arange(len(source_vertices))
    remapped = lut[f[keep]]
    if not np.array_equal(source_vertices[remapped], f[source_faces]):
        raise ValueError("winding or identity drift")
    return dict(
        face=source_faces,
        vertex=source_vertices,
        triangles=remapped,
        raw_bad=np.flatnonzero(raw),
        precision_bad=np.flatnonzero(~raw & rounded),
    )


def write_mesh(path, v, f, vc=None, fc=None):
    def structured(key, types, payload, colors):
        names = ["red", "green", "blue"]
        dtype = types + ([(name, "u1") for name in names] if colors is not None else [])
        if key == "face":
            dtype = [("degree", "u1")] + dtype
        records = np.empty(len(payload), dtype=dtype)
        if key == "vertex":
            for j, label in enumerate(("x", "y", "z")):
                records[label] = payload[:, j]
        else:
            records["degree"] = 3
            records["vertex_indices"] = payload
        if colors is not None:
            for j, label in enumerate(names):
                records[label] = colors[:, j]
        return records

    if len(v) > np.iinfo(np.int32).max:
        raise ValueError("too many vertices")
    verts = structured("vertex", [(k, "<f8") for k in ("x", "y", "z")], v, vc)
    tris = structured("face", [("vertex_indices", "<i4", (3,))], f, fc)
    colors = [f"property uchar {c}" for c in ("red", "green", "blue")]
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(v)}",
        "property double x",
        "property double y",
        "property double z",
    ]
    if vc is not None:
        header.extend(colors)
    header.extend([f"element face {len(f)}", "property list uchar int vertex_indices"])
    if fc is not None:
        header.extend(colors)
    with path.open("xb") as stream:
        stream.write(("\n".join(header + ["end_header", ""])).encode("ascii"))
        verts.tofile(stream)
        tris.tofile(stream)


def read_raw(path):
    import mesh_io

    with path.open("rb") as stream:
        fmt, elements = mesh_io._header(stream)
        if fmt != "binary_little_endian":
            raise ValueError("expected a binary COLMAP Poisson mesh")
        v, f, fc, vc = mesh_io._read_binary(stream, elements, "<")
    if v is None or f is None:
        raise ValueError("missing Poisson mesh")
    return v, f, vc, fc


def run(src, reference, surface, out, region, depth, trim):
    import building_instances as bi
    import mesh_io

    ref = json.loads(reference.read_text())["meshes"]["A"]
    if (
        ref["coordinate_frame"] != "colmap_model"
        or ref["units"] != "m"
        or ref["up_axis"] != "z"
    ):
        raise ValueError("unexpected reference frame")
    cloud = json.loads(surface.read_text())
    if cloud["matrix"] != ref["transform"]["matrix"] or cloud["sha256"] != digest(
        surface.with_name("surface.ply")
    ):
        raise ValueError("source cloud or world frame changed")
    with src.open("rb") as stream:
        lines = []
        for _ in range(100):
            line = stream.readline().strip().decode("ascii")
            lines.append(" ".join(line.split()))
            if line == "end_header":
                break
    for expected in (
        f"comment --depth {depth}",
        f"comment --trim {trim:.6f}",
        f"comment --out {src.resolve()}",
        f"comment --in {surface.with_name('surface.ply').resolve()}",
    ):
        if " ".join(expected.split()) not in lines:
            raise ValueError("source mesh header mismatch: " + expected)
    v, f, vc, fc = read_raw(src)
    local, _ = bi._apply_transform(v, ref["transform"])
    selected = select(v, f, local)
    a, b = selected["vertex"], selected["face"]
    out.mkdir(exist_ok=False, parents=True)
    path = out / "surface.ply"
    mapping = out / "original_indices.npz"
    write_mesh(
        path,
        v[a],
        selected["triangles"],
        None if vc is None else vc[a],
        None if fc is None else fc[b],
    )
    np.savez_compressed(
        mapping, **{k: w for k, w in selected.items() if k != "triangles"}
    )
    record = dict(
        raw_sha256=digest(src),
        surface_sha256=digest(surface),
        mapping_sha256=digest(mapping),
        raw_path=str(src.resolve()),
        raw_faces=len(f),
        raw_vertices=len(v),
        raw_bad=len(selected["raw_bad"]),
        precision_bad=len(selected["precision_bad"]),
        voxel_m=cloud["voxel_m"],
        source_cloud_sha256=cloud["sha256"],
        depth=depth,
        trim=trim,
        region=region,
        stage="M3",
        code_sha256=digest(Path(__file__)),
    )
    mesh = mesh_io.load_mesh(path)
    if (
        not np.array_equal(mesh["vertices"], v[a])
        or not np.array_equal(a[mesh["faces"]], f[b])
        or (vc is not None and not np.array_equal(mesh["colors"], vc[a]))
        or (fc is not None and not np.array_equal(mesh["face_colors"], fc[b]))
    ):
        raise ValueError("surface readback mismatch")
    local_check, _ = bi._apply_transform(mesh["vertices"], ref["transform"])
    if (
        not np.array_equal(local_check, local[a])
        or invalid_faces(local_check, mesh["faces"]).any()
        or invalid_faces(local_check.astype(float), mesh["faces"]).any()
    ):
        raise ValueError("transformed surface mismatch")
    entry = {
        k: ref[k]
        for k in (
            "coordinate_frame",
            "units",
            "up_axis",
            "transform",
            "transform_fit",
            "target_frame",
        )
    }
    entry.update(
        path=str(path.resolve()),
        file_sha256=digest(path),
        digest=mesh_io.mesh_digest(mesh),
        vertices=len(a),
        faces=len(b),
        degenerate_faces=0,
        non_manifold_edges=mesh["non_manifold_edges"],
        source_mapping=str(mapping.resolve()),
        provenance=record,
    )
    (out / "mesh_manifest.json").write_text(
        json.dumps({"meshes": {"A": entry}}, indent=2, allow_nan=False) + "\n"
    )
    print(
        region,
        depth,
        trim,
        "invalid raw / additional local / final faces",
        record["raw_bad"],
        record["precision_bad"],
        len(b),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ["src", "reference", "surface", "out"]:
        ap.add_argument(key, type=Path)
    ap.add_argument("--region", required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--trim", type=int, required=True)
    run(**vars(ap.parse_args()))


if __name__ == "__main__":
    main()
