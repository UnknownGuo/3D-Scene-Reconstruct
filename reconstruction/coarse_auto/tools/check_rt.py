"""Auditor for a portable sionna-coarse/1 bundle, with optional comparison to Blender readback.
Use the Sionna Python on CPU. No paths, emitters or receivers are created.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def arrays(path, nv, nf):
    # Only the precise writer contract. No general-purpose PLY support is assumed.
    b = path.read_bytes()
    header, sep, rest = b.partition(b"end_header\n")
    info = header.decode("ascii").splitlines()
    need(
        sep
        and info
        == [
            "ply",
            "format binary_little_endian 1.0",
            "element vertex " + str(nv),
            "property float x",
            "property float y",
            "property float z",
            "element face " + str(nf),
            "property list uchar int vertex_indices",
        ],
        str(path),
    )
    need(len(rest) == nv * 12 + nf * 13, "unexpected stride")
    vertices = np.frombuffer(rest, "<f4", count=nv * 3).reshape(-1, 3)
    faces = np.frombuffer(
        rest, dtype=[("n", "u1"), ("idx", "<i4", (3,))], offset=nv * 12
    )
    need((faces["n"] == 3).all(), "expected triangles")
    return vertices, faces["idx"]


def validate(path, native=False):
    import sionna.rt as rt

    manifest = read(path / "manifest.json")
    need(
        manifest["format"] == "sionna-coarse/1" and manifest["unit"] == "m",
        "bundle format",
    )
    need(
        not manifest["merge_shapes"] and manifest["gap_policy"] == "mark_only",
        "metadata mode",
    )
    check_files = manifest["files"]
    for name in ("scene.xml", "faces.npz", "gaps.json", "gaps.npz", "lower_walls.json"):
        need(digest(path / name) == check_files[name], "hash: " + name)
    rows = manifest["objects"]
    for uid, row in rows.items():
        name = row["name"]
        need(
            row["uid"] == uid
            and row["file"] == "meshes/" + name + ".ply"
            and Path(name).name == name,
            uid,
        )
        need(digest(path / row["file"]) == row["sha256"], "hash: " + uid)
        need(
            row["variant"] in ("common", "core")
            and row["source"] in ("observed", "inferred"),
            "layer: " + uid,
        )
        if row["role"] == "wall":
            need(
                not row["basis"]["skirt"] and row["variant"] == "core", "skirt: " + uid
            )
        if row["role"] == "vehicle":
            need(row["check"]["closed"], "body: " + uid)
    if native:
        p = path.parent
        need(manifest["blend_sha256"] == digest(p / "model.blend"), "model changed")
        need(
            set(read(p / "readlayers.json")[1]) == set(rows), "native EM layer differs"
        )
        source = read(p / "readback.json")
        saved = dict(np.load(p / "readback.npz", allow_pickle=False))
    sc = rt.load_scene(str((path / "scene.xml").resolve()), merge_shapes=False)
    need(not sc.transmitters and not sc.receivers, "scene must be passive")
    need(
        len(sc.objects) == len(rows)
        and set(sc.objects) == {v["name"] for v in rows.values()},
        "objects",
    )
    side = dict(np.load(path / "faces.npz", allow_pickle=False))
    seen = set()
    nv = nf = nc = 0
    for uid, row in rows.items():
        name = row["name"]
        obj = sc.objects[name]
        need(obj.radio_material.name == row["material_proxy"], "material: " + name)
        mesh = obj.mi_mesh
        v, f = arrays(path / row["file"], mesh.vertex_count(), mesh.face_count())
        need(
            len(f) == row["check"]["triangles"] and len(v) == row["check"]["vertices"],
            name,
        )
        rv = np.asarray(mesh.vertex_positions_buffer()).reshape(-1, 3)
        rf = np.asarray(mesh.faces_buffer()).reshape(-1, 3)
        need(np.array_equal(v, rv), "loaded positions differ: " + uid)
        need(np.array_equal(f, rf), "loaded face order differs: " + uid)
        if native:
            d = source[uid]
            M = np.asarray(d["M"])
            world = (saved[uid + "_v"] @ M[:3, :3].T + M[:3, 3]).astype("<f4")
            need(
                np.array_equal(v, world) and np.array_equal(f, saved[uid + "_f"]),
                "Blender: " + uid,
            )
            need(
                row["category"] == d["cls"]
                and all(
                    row[k] == d[k]
                    for k in ("role", "source", "variant", "attributes", "parent_id")
                ),
                "tags: " + uid,
            )
        for attr in row["attributes"]:
            key = name + "_" + attr
            need(key not in seen and side[key].shape == (len(f),), key)
            if native:
                need(np.array_equal(side[key], saved[uid + "_" + attr]), key)
            seen.add(key)
        if row["role"] == "vehicle":
            need(set(np.unique(side[name + "_part"])) == set(range(5)), "parts: " + uid)
            nc += 1
        nv += len(v)
        nf += len(f)
    need(seen == set(side), "orphan face data")
    g = read(path / "gaps.json")
    with np.load(path / g["file"], allow_pickle=False) as gap:
        a = gap["flags"]
        need(list(a.shape) == g["shape"] and not g["closed_by_export"], "gap policy")
        for k, n in g["cells_per_bit"].items():
            need(int(np.count_nonzero(a & int(k))) == n, "gaps: " + k)
        frac = gap["uncovered_fraction"]
        need(((frac >= 0) & (frac <= 1)).all(), "fraction")
    return dict(
        objects=len(rows),
        vertices=nv,
        triangles=nf,
        closed_cars=nc,
        attributes=len(seen),
        loaded_mesh_buffers_exact=True,
        checked_against_native=native,
        solver_calls=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", type=Path, nargs="+")
    parser.add_argument(
        "--native",
        action="store_true",
        help="also compare with native files in the parent of each rt directory",
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import mitsuba as mi

    mi.set_variant("llvm_ad_mono_polarized")
    import drjit as dr

    dr.set_thread_count(2)
    result = {}
    for path in args.bundles:
        record = validate(path.resolve(), args.native)
        result[str(path)] = record
        print(path, record, flush=True)
    if args.report:
        with args.report.open("x") as stream:
            json.dump(result, stream, indent=1)


if __name__ == "__main__":
    main()
