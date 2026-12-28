"""Blender readback adapter. Verify the saved file and an independently edited copy."""

import hashlib
import json
import time
from collections import Counter

import numpy as np

from ..contact import contact_limit
from .artifacts import digest, verified_inventory
from .checks import SurfaceChecks, check_solid, ground_sampler


def reopen(style, path):
    style.bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=True)
    style.C.view_layer.update()


def snapshot_objects(objects):
    records = {}
    for ob in objects:
        vertices = np.empty((len(ob.data.vertices), 3), "f")
        ob.data.vertices.foreach_get("co", vertices.ravel())
        faces = np.empty(len(ob.data.loops), "i")
        ob.data.loops.foreach_get("vertex_index", faces)
        signature = hashlib.sha256(vertices.tobytes() + faces.tobytes()).hexdigest()
        records[ob["uid"]] = (
            np.array(ob.matrix_world),
            signature,
            ob["source"],
            ob["evidence"],
            ob.users_collection[0].name,
            ob.data.name,
        )
    return records


def world_mesh(ob, palette, *, instance=None):
    mesh = ob.data
    vertices = np.empty((len(mesh.vertices), 3), "f")
    mesh.vertices.foreach_get("co", vertices.ravel())
    mesh.calc_loop_triangles()
    triangles = np.empty((len(mesh.loop_triangles), 3), "i")
    mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
    polygons = np.empty(len(triangles), "i")
    mesh.loop_triangles.foreach_get("polygon_index", polygons)
    colors = np.empty(len(mesh.polygons), "i")
    mesh.polygons.foreach_get("material_index", colors)
    materials = np.array([palette[int(m.name[:2])] for m in mesh.materials], dtype="u1")
    matrix = np.array(ob.matrix_world)
    if instance is not None:
        # Coordinate equality alone cannot recover distinct vertices on touching parts.
        instance[ob.name + "_f"] = triangles
        instance[ob.name + "_matrix"] = matrix
    world = vertices @ matrix[:3, :3].T + matrix[:3, 3]
    return matrix, world, world[triangles], materials[colors[polygons]]


def vehicle_parts(asset, expected, triangles):
    """Read semantic parts from the very same template as the saved mesh."""
    if digest(asset) != expected:
        raise ValueError("vehicle template changed")
    with np.load(asset) as data:
        if "names" not in data:
            return None
        names = data["names"].astype(str)
        if names.shape != (len(data["v"]),):
            raise ValueError("vehicle template vertex labels")
    # Model-specific body panel names have one common physical material.
    wheels = sorted(n for n in set(names) if n.startswith("wheel"))
    part = np.zeros(len(names), "i")
    for i, name in enumerate(wheels, 1):
        part[names == name] = i
    face_labels = part[triangles]
    if not np.all(face_labels == face_labels[:, :1]):
        raise ValueError("mixed vehicle components")
    return face_labels[:, 0]


def inspect_geometry(style, path, inventory, allowed):
    scene = style.C.scene
    with np.load(path / "land.npz") as land:
        surface = SurfaceChecks({name: land[name] for name in ("src", "w", "h", "level", "cls")})
    stats, views = Counter(), Counter()
    targets, failures = {}, []
    triangles, layers, colors, indices, keys = [], [], [], [], []
    palette = np.array(style.pal)
    instances = {}
    for ob in scene.objects:
        key, kind, status = ob.name, ob["cls"], ob["source"]
        layer = style.G.index(ob.users_collection[0].name)
        assert key == ob["uid"] and ob.type == "MESH" and len(ob.users_collection) == 1
        count = len(ob.data.polygons)
        stats[kind] += count
        if count > 16000:
            failures.append([key, "face limit"])
        capture = instances if kind == "vehicle" and layer != 10 else None
        matrix, vertices, faces, rgb = world_mesh(ob, palette, instance=capture)
        if capture is not None:
            row = inventory[key]
            asset = style.P / "assets/vehicles" / (row["mesh"] + ".npz")
            parts = vehicle_parts(asset, row["asset"], capture[key + "_f"])
            if parts is not None:
                capture[key + "_parts"] = parts
        normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        if not np.isfinite(vertices).all() or (np.linalg.norm(normals, axis=1) < 1.0e-9).any():
            failures.append([key, "geometry"])
        if kind in ("terrain", "vegetation", "water"):
            if (normals[:, 2] <= 0).any():
                failures.append([key, "winding"])
            surface.record_top(layer, kind, count, vertices, faces)
        elif kind == "shore":
            assert ob["role"] == "water_land_seam" and ob["evidence"] == "land.npz"
            surface.record_shore(key, layer, status, count, faces, normals)
        else:
            check_solid(ob, matrix, vertices, faces, inventory, allowed, failures)
            if status != "candidate" and kind not in targets:
                targets[kind] = key
            views[kind + "_" + status] += 1
        if layer != 10:
            triangles.append(faces.astype("f"))
            layers.append(np.full(len(faces), layer, "u1"))
            colors.append(rgb)
            indices.append(np.full(len(faces), len(keys), "i"))
            keys.append(key)
    surface.finish(stats["shore"], scene.get("shore_faces", 0))
    np.savez(
        path / "render.npz",
        xyz=np.concatenate(triangles),
        layer=np.concatenate(layers),
        rgb=np.concatenate(colors),
        index=np.concatenate(indices),
        id=np.asarray(keys),
        **instances,
    )
    cast = ground_sampler(surface.ground, surface.surface["src"].shape)
    return cast, targets, stats, views, failures


def contact_errors(style, inventory, cast):
    wheel, missing, unsupported = {}, 0, 0
    for key, row in inventory.items():
        if row["status"] == "candidate":
            continue
        if row["cls"] == "tree":
            z = cast(np.array(row["center"]))
            unsupported += int(z is None or abs(z - row["bottom"]) > 0.4)
        if row["cls"] != "vehicle":
            continue
        matrix = np.array(style.bpy.data.objects[key].matrix_world)
        with np.load(style.P / "assets/vehicles" / (row["template"] + ".npz")) as data:
            points = data["contacts"] @ matrix[:3, :3].T + matrix[:3, 3]
        wheel[key] = []
        for point in points:
            z = cast(point[:2])
            missing += int(z is None)
            wheel[key].append(float(point[2] - z) if z is not None else None)
    return wheel, missing, unsupported


def check_edit(style, path, targets):
    # Even a scene without objects can be tested by moving a tile.
    context = style.C
    if not targets:
        targets["surface"] = next(iter(context.scene.objects)).name
    before = snapshot_objects(context.scene.objects)
    assert len(before) == len(context.scene.objects)
    delta = {}
    for i, name in enumerate(targets.values()):
        delta[name] = [0.75, i + 0.25, -0.3]
        ob = style.bpy.data.objects[name]
        ob.location = np.asarray(ob.location) + delta[name]
    context.view_layer.update()
    context.preferences.filepaths.save_version = 0
    dest = path / "edit-test.blend"
    style.bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True)
    reopen(style, dest)
    style.check_modes()
    after = snapshot_objects(context.scene.objects)
    assert before.keys() == after.keys()
    for key, (matrix, *rest) in before.items():
        other, *result = after[key]
        assert rest == result
        matrix[:3, 3] += delta.get(key, [0, 0, 0])
        assert np.allclose(matrix, other, atol=0.0001), key
    return len(before)


def verify_scene(style, path, site):
    import resource

    artifact = path / "Scene.blend"
    sha = digest(artifact)
    start = time.monotonic()
    reopen(style, artifact)
    elapsed = time.monotonic() - start
    style.check_modes()
    assert style.C.window.workspace.name == style.MODES[0]
    assert not style.bpy.data.texts and not style.bpy.data.libraries
    inventory, allowed = verified_inventory(style.C.scene, path)
    cast, targets, stats, views, failures = inspect_geometry(style, path, inventory, allowed)
    wheel, missing, unsupported = contact_errors(style, inventory, cast)
    count = check_edit(style, path, targets)
    assert sha == digest(artifact)
    errors = np.array([abs(e) for row in wheel.values() for e in row if e is not None])
    quantiles = np.percentile(errors, [50, 90, 100]).tolist() if len(errors) else []
    log = dict(
        sha=sha,
        elapsed=elapsed,
        objects=count,
        summary=dict(views),
        faces=dict(stats),
        size=artifact.stat().st_size,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        errors=failures,
        moved=targets,
        contact=wheel,
        missing=missing,
        over=int((errors > contact_limit()).sum()),
        abs_wheel=quantiles,
        tree_base_open_or_gt40=unsupported,
    )
    (path / "qa.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
    print(
        site,
        failures[:6],
        targets,
        len(errors),
        quantiles,
        missing,
        log["over"],
        unsupported,
        flush=True,
    )
    assert not failures, failures[:3]
