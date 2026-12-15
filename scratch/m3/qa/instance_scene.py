"""Read a bound, triangle-coloured macro product without relying on a PLY importer.

Each macro class has one colour from the shared vocabulary. Instance IDs
are preserved as selectable objects, including ungrouped surface classes.
The "street" view is a presentation crop; it never feeds a vote or a solver.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_product(root):
    folder = root / "product"
    manifest = folder / "manifest.json"
    info = json.loads(manifest.read_text())
    opt = options()
    if info["classes"] != opt["class_names"] or info["palette"] != [
        list(bytes.fromhex(c)) for c in opt["semantic"]
    ]:
        raise ValueError("product and class vocabulary disagree")
    ply = folder / "macro7.ply"
    arrays = folder / "faces.npz"
    for path in (ply, arrays):
        if sha(path) != info["outputs"][path.name]:
            raise ValueError("changed product " + path.name)
    nv, n = info["vertices"], info["faces"]
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\n"
        "property float y\nproperty float z\nelement face %d\nproperty list uchar int vertex_indices\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        % (nv, n)
    ).encode()
    if ply.stat().st_size != len(header) + 12 * nv + 16 * n:
        raise ValueError("unexpected product length")
    with ply.open("rb") as stream:
        if stream.read(len(header)) != header:
            raise ValueError("unsupported product layout")
    v = np.memmap(ply, "<f4", "r", offset=len(header), shape=(nv, 3))
    dt = np.dtype([("size", "u1"), ("f", "<i4", 3), ("rgb", "u1", 3)])
    p = np.memmap(ply, dt, "r", offset=len(header) + v.nbytes, shape=(n,))
    f = np.ascontiguousarray(p["f"])
    with np.load(arrays) as z:
        pack = {
            name: z[name]
            for name in (
                "label_id",
                "evidence_type",
                "building_instance_id",
                "vehicle_candidate_id",
            )
        }
        if z["source_f_sha1"].item() != hashlib.sha1(f.tobytes()).hexdigest():
            raise ValueError("face order mismatch")
    if (
        (p["size"] != 3).any()
        or f.min() < 0
        or f.max() >= nv
        or not np.isfinite(v).all()
        or not np.array_equal(
            np.array(info["palette"], "u1")[pack["label_id"]], p["rgb"]
        )
    ):
        raise ValueError("bad source triangles or colours")
    return v, f, pack, sha(manifest)


def grouping(pack):
    lab, ev, bid, vid = [
        pack[k]
        for k in (
            "label_id",
            "evidence_type",
            "building_instance_id",
            "vehicle_candidate_id",
        )
    ]
    if (
        lab.ndim != 1
        or not all(
            t.shape == lab.shape and t.dtype.kind in "iu" for t in [lab, ev, bid, vid]
        )
        or min(lab.min(), ev.min(), bid.min(), vid.min()) < 0
        or lab.max() > 7
        or ev.max() > 2
        or np.any((lab == 0) != (ev == 0))
        or np.any((bid > 0) & (lab != 1))
        or np.any((vid > 0) & (lab != 7))
    ):
        raise ValueError("unexpected instance or evidence owner")
    # Zero IDs retain their actual macro class and are never given new IDs.
    return np.where(bid > 0, 7 + bid, np.where(vid > 0, -vid, lab)).astype("i4")


def parts(group, selection):
    chosen = np.flatnonzero(selection)
    perm = chosen[np.argsort(group[chosen], kind="stable")]
    bounds = np.r_[0, np.flatnonzero(np.diff(group[perm])) + 1, len(perm)]
    for i, j in zip(bounds[:-1], bounds[1:], strict=True):
        if i < j:
            yield int(group[perm[i]]), perm[i:j]


def key_style(code, opt):
    color = opt["semantic"]
    if code < 0:
        return "V", -code, color[7]
    if code > 7:
        return "B", code - 7, color[1]
    return "C", code, color[code]


def palette(group, opt):
    result = np.empty((len(group), 3), "u1")
    for code, ix in parts(group, np.ones(len(group), bool)):
        result[ix] = list(bytes.fromhex(key_style(code, opt)[2]))
    return result


def basis(azimuth, elevation):
    theta, alpha = np.deg2rad([azimuth, elevation])
    right = np.array([np.cos(theta), np.sin(theta), 0])
    direction = np.array(
        [np.sin(theta) * np.cos(alpha), -np.cos(theta) * np.cos(alpha), np.sin(alpha)]
    )
    return np.array([right, np.cross(direction, right), direction])


def crop(v, f, frame, pad=0.0):
    _, xc, yc, zc, w, h, az, el, *_ = frame
    axes = basis(az, el)
    result = np.zeros(len(f), bool)
    for start in range(0, len(f), 250000):
        g = slice(start, start + 250000)
        points = v[f[g]].mean(1)
        loc = (points - [xc, yc, zc]) @ axes[:2].T
        result[g] = (np.abs(loc) <= (np.array([w, h]) * 0.5 + pad)).all(1)
    return result


def options():
    path = Path(__file__).resolve()
    opt = json.loads(path.with_suffix(".json").read_text())
    table = json.loads(
        (path.parents[3] / "configs/scene_vocab_macro7.json").read_text()
    )["classes"]
    if [row["class_id"] for row in table] != list(range(1, 8)):
        raise ValueError("unexpected macro class order")
    opt["class_names"] = ["unknown"] + [row["label"] for row in table]
    opt["semantic"] = ["000000"] + [bytes(row["rgb"]).hex().upper() for row in table]
    if len(set([*opt["semantic"], opt["empty"]])) != 9 or any(
        len(k) != 6 for k in opt["semantic"]
    ):
        raise ValueError("ambiguous colour or background")
    return opt
