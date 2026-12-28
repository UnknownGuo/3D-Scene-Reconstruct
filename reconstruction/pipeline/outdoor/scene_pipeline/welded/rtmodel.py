"""Binary PLY writer/reader and a minimal Sionna RT 2.2 XML compiler."""

import hashlib
import math
import os
from numbers import Real
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

FACETS = np.dtype([("group", "<i4"), ("evidence", "u1"), ("role", "u1"), ("material", "u1")])
DT = np.dtype([("n", "u1"), ("f", "<i4", (3,))])


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def _header(nv, nf):
    return (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {nv}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {nf}\n"
        "property list uchar int vertex_indices\nend_header\n"
    ).encode("ascii")


def require_unmasked(value):
    """Conversion with asarray would expose a missing element's storage value."""
    if np.ma.is_masked(value):
        raise ValueError("masked values cannot be encoded")


def numeric_array(value):
    """Require real scalars before mixed booleans or imaginary parts can be lost."""
    def check(item):
        if isinstance(item, (list, tuple)):
            for child in item:
                check(child)
        elif isinstance(item, np.ndarray):
            require_unmasked(item)
            if item.dtype.kind not in "fiu":
                raise ValueError("expected a real numeric array")
        elif isinstance(item, (bool, np.bool_)) or not isinstance(item, Real):
            raise ValueError("expected a real numeric value")

    check(value)
    result = np.asarray(value)
    if result.dtype.kind not in "fiu":
        raise ValueError("expected a real numeric array")
    return result


def valid_solver_options(options):
    return (isinstance(options, dict) and set(options) == {"diffraction", "edge_diffraction"}
            and options["diffraction"] is True and options["edge_diffraction"] is False)


def storemesh(path, v, f):
    v, f = numeric_array(v), numeric_array(f)
    if (v.ndim != 2 or v.shape[1] != 3 or not len(v) or v.dtype.kind not in "fiu"
            or f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu"
            or int(f.min()) < 0 or int(f.max()) >= len(v) or int(f.max()) > np.iinfo(np.int32).max):
        raise ValueError("invalid PLY triangle inputs")
    with np.errstate(over="ignore"):
        v = np.ascontiguousarray(v, "<f4")
    if not np.isfinite(v).all():
        raise ValueError("invalid PLY positions")
    f = np.ascontiguousarray(f, "<i4")
    q = np.empty(len(f), DT)
    q["n"] = 3
    q["f"] = f
    p = Path(path)
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("wb") as w:
        w.write(_header(len(v), len(f)))
        v.tofile(w)
        q.tofile(w)
    return {"vertices": len(v), "faces": len(f), "xyz_sha256": digest(v), "tri_sha256": digest(f)}


def readmesh(path):
    with open(path, "rb") as f:
        # Only accept the writer's exact layout. Decoded array hashes alone
        # cannot distinguish reordered properties or different scalar types.
        lines = [f.readline(128) for _ in range(9)]
        nv = int(lines[2].removeprefix(b"element vertex "))
        nf = int(lines[6].removeprefix(b"element face "))
        header = _header(nv, nf)
        if nv < 0 or nf < 0 or b"".join(lines) != header:
            raise ValueError("unexpected PLY header")
        size = len(header) + nv * 3 * np.dtype("<f4").itemsize + nf * DT.itemsize
        if os.fstat(f.fileno()).st_size != size:
            raise ValueError("incorrect PLY payload size")
        v = np.fromfile(f, "<f4", count=3 * nv).reshape(nv, 3)
        t = np.fromfile(f, DT, count=nf)
        if not np.isfinite(v).all():
            raise ValueError("nonfinite PLY vertices")
        if (len(t) != nf or not (t["n"] == 3).all() or f.read(1)
                or (nf and (t["f"].min() < 0 or t["f"].max() >= nv))):
            raise ValueError("invalid triangle data")
        return v, t["f"].copy()


def frequency_hz(config, value):
    """Only None selects the material reference frequency, in Hz."""
    if value is None:
        value = config["reference_frequency_hz"]
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Positive frequency required")
    try:
        hz = float(value)
    except OverflowError as exc:
        raise ValueError("Unrepresentable frequency") from exc
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError("Positive frequency required")
    return hz


def frequency_params(config, mat, freq):
    freq = frequency_hz(config, freq)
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
    freq = frequency_hz(materials, freq)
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
