"""Assemble private, original-triangle coarse objects and a baseline-only RT scene.

No changes to candidate membership, labels, vertices, topology or evidence.
The file list is closed: no reference photos, alternate materials or ground trials.
"""

import argparse
import csv
from pathlib import Path
import shutil
from xml.etree import ElementTree

import numpy as np

from scratch.m3.qa import core_checkpoints, instance_scene, scene_bundle
from scratch.m3.rf import solve
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def read_ply(path, nv, nf, colour):
    # Strictly the two formats emitted by this project.
    head = (
        "ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\n"
        "property float y\nproperty float z\nelement face %d\nproperty list uchar int vertex_indices\n"
        % (nv, nf)
    )
    fields = [("n", "u1"), ("ids", "<i4", 3)]
    if colour:
        head += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        fields.append(("rgb", "u1", 3))
    header = (head + "end_header\n").encode("ascii")
    dt = np.dtype(fields)
    if (
        nv <= 0
        or nf <= 0
        or path.stat().st_size != len(header) + 12 * nv + dt.itemsize * nf
    ):
        raise ValueError("invalid PLY length")
    with path.open("rb") as stream:
        if stream.read(len(header)) != header:
            raise ValueError("unexpected PLY layout")
    v = np.memmap(path, "<f4", "r", offset=len(header), shape=(nv, 3))
    f = np.memmap(path, dt, "r", offset=len(header) + 12 * nv, shape=(nf,))
    if (
        np.any(f["n"] != 3)
        or not np.isfinite(v).all()
        or f["ids"].min() < 0
        or f["ids"].max() >= nv
    ):
        raise ValueError("invalid triangle")
    return v, f["ids"], f["rgb"] if colour else None


def compare_geometry(v, f, local, tri, ids):
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not ids.size
        or len(ids) != len(tri)
        or ids[0] < 0
        or ids[-1] >= len(f)
        or (ids[1:] <= ids[:-1]).any()
    ):
        raise ValueError("bad face index")
    for j in range(0, len(ids), 200000):
        sl = slice(j, j + 200000)
        if not np.array_equal(local[tri[sl]], v[f[ids[sl]]]):
            raise ValueError("triangle correspondence lost")


def copy_bound(src, dst, expected):
    if dst.exists() or digest(src) != expected:
        raise ValueError("unbound asset " + src.name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    if digest(dst) != expected:
        raise ValueError("copy mismatch")


def local_product(root, out):
    src = root / "product"
    m = load_json(src / "manifest.json")
    if (
        m["scope"] != "macro7_only"
        or m["up"] != "z"
        or m["unit"] != "m"
        or set(m["outputs"]) != {"macro7.ply", "evidence.ply", "faces.npz"}
        or m["evidence"] != ["unknown", "observed", "inferred"]
    ):
        raise ValueError("different scene contract")
    dst = out / "product"
    copy_bound(
        src / "manifest.json", dst / "manifest.json", digest(src / "manifest.json")
    )
    for name, h in m["outputs"].items():
        copy_bound(src / name, dst / name, h)
    v, f, p, h = instance_scene.load_product(out)
    instance_scene.grouping(p)
    ev = p["evidence_type"]
    vv, ff, cc = read_ply(dst / "evidence.ply", len(v), len(f), True)
    if (
        not np.array_equal(vv, v)
        or not np.array_equal(ff, f)
        or not np.array_equal(cc, np.asarray(m["evidence_palette"], "u1")[ev])
    ):
        raise ValueError("evidence mesh mismatch")
    with np.load(dst / "faces.npz") as a:
        owners = a["rf_layer"]
        if (
            a["source_face_count"].item() != len(f)
            or not np.array_equal(a["matrix"], m["source_to_local"])
            or list(a["classes"]) != m["classes"][1:]
            or owners.shape != (len(f),)
        ):
            raise ValueError("wrong pose or vocabulary")
    return m, v, f, p, h, owners


def baseline_plan(m, scene):
    case = scene["scenarios"]["baseline"]
    groups = m["rf_layers"]
    if (
        m["binding"] != scene["binding"]
        or m["source_to_local"] != scene["matrix"]
        or m["frame"] != scene["frame"]
        or scene["owner_names"] != groups
        or len(groups) != len(set(groups))
        or set(groups) != set(case["objects"])
        or case["faces"] != m["faces"]
        or case["path"] != "baseline.xml"
    ):
        raise ValueError("different RF base")
    for k in groups:
        item = scene["registry"][k]
        if (
            not k.isidentifier()
            or item["source"] != "master"
            or case["objects"][k]["layer"] != k
            or item["file"] != f"meshes/{k}.ply"
            or item["indices"] != f"meshes/{k}.npy"
        ):
            raise ValueError("unexpected proxy or asset")
    return dict(
        scenarios={"baseline": case},
        registry={k: scene["registry"][k] for k in groups},
        owner_names=groups,
        frame=scene["frame"],
        source_manifest=m["inputs"]["rf2/scene.json"],
    )


def radio(root, out, m, v, f, owner):
    rf = root / "rf2"
    if digest(rf / "scene.json") != m["inputs"]["rf2/scene.json"]:
        raise ValueError("wrong scene")
    cropped = baseline_plan(m, load_json(rf / "scene.json"))
    files = solve.bound_files(rf, cropped, ["baseline"])
    dst = out / "rf2"
    for name, h in files.items():
        copy_bound(rf / name, dst / name, h)
    xml = ElementTree.parse(dst / "baseline.xml").getroot()
    refs = [a.get("value") for a in xml.findall(".//string[@name='filename']")]
    if sorted(refs) != sorted(row["file"] for row in cropped["registry"].values()):
        raise ValueError("unmapped shape")
    counts = {}
    for j, k in enumerate(cropped["owner_names"]):
        row = cropped["registry"][k]
        ids = np.load(dst / row["indices"])
        if not np.array_equal(np.flatnonzero(owner == j), ids):
            raise ValueError("source ownership mismatch")
        u, g, _ = read_ply(dst / row["file"], row["vertices"], row["faces"], False)
        compare_geometry(v, f, u, g, ids)
        counts[k] = len(ids)
    if sum(counts.values()) != len(f):
        raise ValueError("unassigned material")
    publish(dst / "scene.json", cropped)
    return counts


def object_mesh(folder, code, v, f, take, palette, lab, ev):
    from roof_evidence import write_colors

    colours = palette[lab[take]]
    if not (lab[take] == lab[take[0]]).all() or not np.isin(ev[take], [1, 2]).all():
        raise ValueError("mixed or missing class")
    used, inv = np.unique(f[take].ravel(), return_inverse=True)
    dest = folder / (code + ".ply")
    face_file = folder / (code + ".npy")
    write_colors(dest, v[used], inv.reshape(-1, 3), colours)
    np.save(face_file, take.astype("<i8"))
    local, tri, rgb = read_ply(dest, len(used), len(take), True)
    ids = np.load(face_file)
    if not np.array_equal(ids, take) or not np.array_equal(colours, rgb):
        raise ValueError("changed object")
    compare_geometry(v, f, local, tri, ids)
    tri_xyz = local[tri].astype("f8")
    area = 0.5 * np.linalg.norm(
        np.cross(tri_xyz[:, 1] - tri_xyz[:, 0], tri_xyz[:, 2] - tri_xyz[:, 0]), axis=1
    )
    if not np.all(area > 0) or not np.isfinite(area).all():
        raise ValueError("bad object surface")
    observed = ev[ids] == 1
    return dict(
        faces=len(ids),
        observed=int(observed.sum()),
        inferred=int((~observed).sum()),
        surface_m2=round(float(area.sum()), 4),
        observed_m2=round(float(area[observed].sum()), 4),
        span_z_m=round(float(np.ptp(local[:, 2].astype("f8"))), 4),
    )


def objects(root, out, m, v, f, p):
    source = root / "bodies"
    if m["inputs"]["bodies/catalog.json"] != digest(source / "catalog.json"):
        raise ValueError("different building catalog")
    cat = load_json(source / "catalog.json")
    if cat["sha256"] != digest(source / "cores.npz") or cat["binding"] != m["binding"]:
        raise ValueError("different candidates")
    with np.load(source / "cores.npz") as z:
        cores = z["candidate"]
    lab = p["label_id"]
    ev = p["evidence_type"]
    core_checkpoints.membership(
        cat["candidates"], lab, cores, p["building_instance_id"]
    )
    meta = {row["core"]: row for row in cat["candidates"]}
    folder = out / "objects"
    folder.mkdir()
    palette = np.asarray(m["palette"], "u1")
    rows = []
    totals = {}
    for kind, label, values in [("C", 1, cores), ("V", 7, p["vehicle_candidate_id"])]:
        if sorted(set(np.unique(values).tolist())) != list(
            range(int(values.max()) + 1)
        ):
            raise ValueError("non-sequential groups")
        start = len(rows)
        for key, ids in scene_bundle.groups(values):
            code = f"C{key:02}" if kind == "C" else f"V{key:03}"
            if kind == "C" and meta[key]["faces"] != len(ids):
                raise ValueError("source count drift")
            row = dict(
                code=code,
                label=label,
                building=(meta[key]["building"] or "") if kind == "C" else "",
                gate=meta[key]["gate"] if kind == "C" else "vehicle_candidate",
            )
            row.update(object_mesh(folder, code, v, f, ids, palette, lab, ev))
            rows.append(row)
        group = rows[start:]
        mapped = sum(x["faces"] for x in group)
        count = int((lab == label).sum())
        unlinked = int(((lab == label) & (values == 0)).sum())
        if mapped + unlinked != count:
            raise ValueError("object coverage drift")
        totals[kind] = dict(
            groups=len(group),
            mapped=mapped,
            unassigned=unlinked,
            observed=sum(r["observed"] for r in group),
            inferred=sum(r["inferred"] for r in group),
            no_direct=sum(r["observed"] == 0 for r in group),
            tiny=sum(r["faces"] <= 2 for r in group),
            official=sum(bool(r["building"]) for r in group),
        )
    publish(out / "objects.json", dict(rows=rows, totals=totals))
    with (out / "objects.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return totals


def run(root, out):
    if out.exists():
        raise FileExistsError(out)
    dst = out / "data"
    dst.mkdir(parents=True)
    m, v, f, p, product, owners = local_product(root, dst)
    print("bound geometry", len(v), len(f), flush=True)
    layers = radio(root, dst, m, v, f, owners)
    print("material layers", layers, flush=True)
    inventory = objects(root, dst, m, v, f, p)
    files = {
        str(a.relative_to(dst)): digest(a)
        for a in sorted(dst.rglob("*"))
        if a.is_file()
    }
    publish(dst / "assets.json", dict(files=files))
    report = dict(
        code=digest(Path(__file__)),
        product=product,
        radio=m["inputs"]["rf2/scene.json"],
        files=len(files),
        bundle=digest(dst / "assets.json"),
        vertices=len(v),
        faces=len(f),
        layers=layers,
        inventory=inventory,
        catalog=files["objects.json"],
        baseline=files["rf2/baseline.xml"],
        size=sum((dst / k).stat().st_size for k in files),
        note="Private, unchanged product with candidate subsets and original source indices. Only master baseline layers. Each nonzero candidate belongs to one subset. Rejected roof candidates remain unnumbered. Vehicle numbers are proposals, not confirmed detections.",
    )
    publish(out / "report.json", report)
    print("private bundle", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
