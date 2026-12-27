"""Binary PLY writer/reader and a minimal Sionna RT 2.2 XML compiler."""

import hashlib
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

FACETS = np.dtype([("group", "<i4"), ("evidence", "u1"), ("role", "u1"), ("material", "u1")])
DT = np.dtype([("n", "u1"), ("f", "<i4", (3,))])


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def storemesh(path, v, f):
    v = np.ascontiguousarray(v, "<f4")
    f = np.ascontiguousarray(f, "<i4")
    h = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(v)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {len(f)}\n"
        "property list uchar int vertex_indices\nend_header\n"
    )
    q = np.empty(len(f), DT)
    q["n"] = 3
    q["f"] = f
    p = Path(path)
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("wb") as w:
        w.write(h.encode("ascii"))
        v.tofile(w)
        q.tofile(w)
    return {"vertices": len(v), "faces": len(f), "xyz_sha256": digest(v), "tri_sha256": digest(f)}


def readmesh(path):
    with open(path, "rb") as f:
        lines = [f.readline().decode("ascii").strip() for _ in range(9)]
        if lines[:2] != ["ply", "format binary_little_endian 1.0"] or lines[-1] != "end_header":
            raise ValueError("unexpected PLY header")
        nv = int(lines[2].split()[-1])
        nf = int(lines[6].split()[-1])
        v = np.fromfile(f, "<f4", count=3 * nv).reshape(nv, 3)
        t = np.fromfile(f, DT, count=nf)
        if len(t) != nf or not (t["n"] == 3).all() or f.read(1):
            raise ValueError("invalid triangle data")
        return v, t["f"].copy()


def frequency_params(config, mat, freq):
    section = config["materials"][mat]
    p = section["parameters"].copy()
    nearest_hz = round(freq)
    p.update(section["frequency_overrides"].get(str(int(nearest_hz)), {}))
    if (
        set(p)
        != {
            "relative_permittivity",
            "conductivity",
            "thickness",
            "scattering_coefficient",
            "xpd_coefficient",
        }
        or not all(math.isfinite(v) for v in p.values())
        or p["relative_permittivity"] < 1
        or p["conductivity"] < 0
        or p["thickness"] <= 0
        or any(not 0 <= p[k] <= 1 for k in ["scattering_coefficient", "xpd_coefficient"])
    ):
        raise ValueError("invalid material " + mat)
    return p


def emit_xml(folder, objects, materials, filename="scene.xml", freq=None):
    root = ET.Element("scene", version="2.1.0")
    freq = freq or materials["reference_frequency_hz"]
    for name in sorted({m["material"] for m in objects}):
        bsdf = ET.SubElement(root, "bsdf", type="radio-material", id="mat-field_" + name)
        for key, value in frequency_params(materials, name, freq).items():
            ET.SubElement(bsdf, "float", name=key, value=str(value))
    for item in objects:
        shape = ET.SubElement(root, "shape", type="ply", id="mesh-" + item["id"])
        ET.SubElement(shape, "string", name="filename", value=item["mesh"])
        ET.SubElement(shape, "boolean", name="face_normals", value="true")
        ET.SubElement(shape, "ref", name="bsdf", id="mat-field_" + item["material"])
    ET.indent(root)
    ET.ElementTree(root).write(Path(folder) / filename, encoding="utf-8", xml_declaration=True)


def derive(v, f, ids):
    """Compact the selected faces and retain a vertex map to the original terrain."""
    indices, ff = np.unique(f[ids].reshape(-1), return_inverse=True)
    return v[indices], ff.reshape(-1, 3).astype("<i4"), indices.astype("<i4")


def stats_of_area(v, f):
    """Compute triangle areas in bounded batches, keeping the original face order."""
    step = 120000
    out = np.empty(len(f), float)
    for i in range(0, len(f), step):
        u = np.asarray(v[f[i : i + step]], dtype=float)
        out[i : i + step] = (
            np.linalg.norm(np.cross(u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]), axis=1) / 2
        )
    return out


def validate_xml(folder, items, name="scene.xml"):
    root = ET.parse(Path(folder) / name).getroot()
    shapes = root.findall("shape")
    if len(shapes) != len(items) or len({r["id"] for r in items}) != len(items):
        raise ValueError("duplicate or missing shape")
    for shape, it in zip(shapes, items, strict=True):
        if (
            shape.attrib["id"] != "mesh-" + it["id"]
            or shape.find("ref").attrib["id"] != "mat-field_" + it["material"]
            or shape.find("string").attrib["value"] != it["mesh"]
            or shape.find("boolean").attrib != {"name": "face_normals", "value": "true"}
        ):
            raise ValueError("manifest mismatch")
    if {bsdf.attrib["id"] for bsdf in root.findall("bsdf")} != {
        "mat-field_" + it["material"] for it in items
    }:
        raise ValueError("bsdf binding")
