"""Compile a small metric library once. Instances may only use similarity transforms.

Kenney Car Kit is stylized. The declared nominal dimensions are engineering
priors, not measured model identity. Adaptation is fixed per type, before
seeing any scene instance, with circular wheels and a common contact plane.
"""

import argparse
from pathlib import Path
import numpy as np

from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def pack(parts):
    vertices, faces, colors, keys = [], [], [], []
    base = 0
    for name, v, f, rgb in parts:
        valid = np.asarray(f, int)
        tri = v[valid]
        norm = np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        )
        vertices.append(v)
        faces.append(base + valid[norm > 1.0e-8])
        colors.append(rgb)
        keys.extend([name] * len(v))
        base += len(v)
    return np.vstack(vertices), np.vstack(faces), np.vstack(colors), np.array(keys)


def coach(spec):
    """Parametric coach for a category without a matching local kit asset."""
    import trimesh

    length, width, height = spec["dimensions_m"]
    r = spec["wheel_radius_m"]
    parts = []

    def add(name, model, center, color):
        parts.append(
            (
                name,
                model.vertices + center,
                model.faces,
                np.tile(np.array(color, "u1"), (len(model.vertices), 1)),
            )
        )

    def wall(dims, center, color):
        add("body", trimesh.creation.box(extents=dims), center, color)

    body = [46, 147, 156]
    glass = [48, 76, 96]
    wall([length, width - 0.04, height - 1.3 * r], [0, 0, (height + 1.3 * r) / 2], body)
    wall([length * 0.958, width - 0.10, 0.43], [0, 0, 1.15 * r], [55, 61, 70])
    for side in [-1, 1]:
        for j in range(8):
            wall(
                [0.112 * length, 0.02, height * 0.36],
                [(j - 3.5) * length * 0.121, side * (width - 0.02) / 2, height * 0.735],
                glass,
            )
        wall(
            [0.025, width * 0.89, height * 0.37],
            [side * (length - 0.025) / 2, 0, height * 0.71],
            glass,
        )
        wall(
            [0.026, width * 0.72, 0.15],
            [side * (length - 0.026) / 2, 0, height * 0.36],
            [240, 229, 155] if side > 0 else [158, 54, 37],
        )
        for j in [-1, 1]:
            name = f"wheel_{j}_{side}"
            wheel = trimesh.creation.cylinder(r, 0.32, sections=24)
            wheel.apply_transform(
                trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
            )
            add(
                name,
                wheel,
                [j * 0.31 * length, side * (width / 2 - 0.17), r],
                [45, 46, 52],
            )
    return pack(parts)


def kit(path, spec):
    import trimesh

    sc = trimesh.load(path, force="scene", process=False)
    bounds = np.array(sc.bounds)
    length, width, height = spec["dimensions_m"]
    radius = spec["wheel_radius_m"]
    native = bounds[1] - bounds[0]
    if not np.allclose(native[0], 1.5, atol=0.02) or abs(bounds[0, 1]) > 0.005:
        raise ValueError("unexpected kit proportions")
    if (
        not np.isclose(
            sc.graph["wheel-front-left"][0][2, 3],
            sc.graph["wheel-front-right"][0][2, 3],
        )
        or sc.graph["wheel-front-left"][0][2, 3] <= sc.graph["wheel-back-left"][0][2, 3]
    ):
        raise ValueError("front axle not identified")
    mid = bounds.mean(0)
    pieces = []
    for name in sorted(sc.graph.nodes_geometry):
        a, key = sc.graph[name]
        part = sc.geometry[key].copy().apply_transform(a)
        rgb = part.visual.to_color().vertex_colors[:, :3]
        raw = np.asarray(part.vertices)
        # GLTF +Z front, +X left, +Y up. Width refers to body, excluding mirrors.
        fwd = (raw[:, 2] - mid[2]) * length / native[2]
        lat = (raw[:, 0] - mid[0]) * width / 1.30
        top = (raw[:, 1] - bounds[0, 1]) * height / native[1]
        if name.startswith("wheel-") and name.endswith(("-left", "-right")):
            center = part.bounds.mean(0)
            fwd = (center[2] - mid[2]) * length / native[2] + (
                raw[:, 2] - center[2]
            ) * (2 * radius / part.extents[2])
            lat = (
                np.sign(center[0]) * width * 0.419
                + (raw[:, 0] - center[0]) * 0.128 * width / part.extents[0]
            )
            top = (raw[:, 1] - part.bounds[0, 1]) * 2 * radius / part.extents[1]
        pieces.append((name, np.stack([fwd, lat, top], axis=1), part.faces, rgb))
    return pack(pieces)


def verify(v, f, c, names, dims):
    if (
        v.shape != c.shape
        or v.ndim != 2
        or v.shape[1] != 3
        or not np.isfinite(v).all()
        or not np.isfinite(c).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or f.min() < 0
        or f.max() >= len(v)
        or not np.issubdtype(f.dtype, np.integer)
        or len(names) != len(v)
        or abs(v[:, 2].min()) > 1.0e-6
        or len(dims) != 3
        or min(dims) <= 0
    ):
        raise ValueError("invalid asset geometry")
    span = np.ptp(v, axis=0)
    if (
        not np.allclose(span[[0, 2]], np.asarray(dims)[[0, 2]], atol=0.001)
        or not 0.998 <= span[1] / dims[1] <= 1.18
    ):
        raise ValueError("invalid nominal dimensions")
    faces = v[f]
    if (
        np.min(
            np.linalg.norm(
                np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1
            )
        )
        <= 1.0e-8
    ):
        raise ValueError("degenerate asset face")
    points = []
    for name in np.unique(names):
        if not name.startswith("wheel"):
            continue
        arr = v[names == name]
        if arr[:, 2].min() > 0.001:
            continue
        d = np.ptp(arr, axis=0)
        if abs(d[0] - d[2]) > 0.001:
            raise ValueError("elliptical wheel")
        points.append(arr[arr[:, 2] < 0.001].mean(axis=0))
    if (
        len(points) != 4
        or len(set(map(tuple, np.sign(points).astype(int)[:, :2]))) != 4
    ):
        raise ValueError("bad ground contacts")
    return np.asarray(points)


def compile_asset(spec, folder):
    if spec["source"] == "coach":
        return coach(spec), None
    file = folder / "Models/GLB format" / (spec["source"] + ".glb")
    if not file.resolve().is_relative_to(folder.resolve()):
        raise ValueError("outside kit")
    return kit(file, spec), digest(file)


def run(source, options, out):
    spec = load_json(options)
    path = source / "License.txt"
    text = path.read_text()
    if "Creative Commons Zero, CC0" not in text or "Kenney" not in text:
        raise ValueError("unexpected asset license")
    out.mkdir(parents=True, exist_ok=False)
    index = {}
    for name, item in spec["choices"].items():
        if not name.isidentifier():
            raise ValueError("unsafe type")
        (v, f, c, names), sha = compile_asset(item, source)
        dims = item["dimensions_m"]
        pts = verify(v, f, c, names, dims)
        dst = out / (name + ".npz")
        np.savez_compressed(
            dst, v=v, f=f.astype("i4"), rgb=c, names=names, contacts=pts
        )
        index[name] = dict(
            sha256=digest(dst),
            source=sha,
            dims=dims,
            span=np.ptp(v, axis=0).tolist(),
            vertices=len(v),
            faces=len(f),
        )
        print(name, len(f), np.ptp(v, axis=0).round(2))
    publish(
        out / "library.json",
        dict(
            choices=index,
            spec=spec,
            license=digest(path),
            code=digest(Path(__file__)),
            attribution="Kenney Car Kit, CC0. Fixed aspect adaptation per body type. Coach locally procedural.",
            note="Metric prototypes for visual use only. Open components and decorative surfaces excluded from RF.",
        ),
    )


def read(root):
    cfg = load_json(root / "library.json")
    if cfg["code"] != digest(Path(__file__)) or set(cfg["spec"]["choices"]) != set(
        cfg["choices"]
    ):
        raise ValueError("changed library")
    assets = {}
    for name, item in cfg["choices"].items():
        f = root / (name + ".npz")
        if (
            not name.isidentifier()
            or item["sha256"] != digest(f)
            or item["dims"] != cfg["spec"]["choices"][name]["dimensions_m"]
        ):
            raise ValueError("bad library member")
        with np.load(f) as z:
            a = dict(z)
        a["dims"] = np.asarray(item["dims"])
        contacts = verify(a["v"], a["f"], a["rgb"], a["names"], a["dims"])
        if not np.allclose(a["contacts"], contacts, atol=1.0e-8):
            raise ValueError("wrong wheel contacts")
        assets[name] = a
    return assets


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "options", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
