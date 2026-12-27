"""Blender adapter for native surfaces, shared solid meshes and inventory objects."""

import json

import numpy as np

from .artifacts import digest, read, set_metadata
from .surface import shared_heights, shore_tiles, surface_tiles, validate_surface


OBJECT_FIELDS = (
    "center",
    "frames",
    "mask_frames",
    "template",
    "score",
    "top",
    "bottom",
    "residual",
    "wheel_source",
    "parent_patch",
    "clipped",
    "asset",
    "roof_form",
    "facade_bands",
    "existence_rule",
    "template_scale",
    "origin_hypothesis",
    "near_views",
)


class SceneWriter:
    def __init__(self, style):
        self.style = style
        self.palette = style.mat()

    def mesh(self, name, vertices, faces, material):
        mesh = self.style.bpy.data.meshes.new(name)
        mesh.from_pydata(vertices.tolist(), [], faces.tolist())
        mesh.update()
        if isinstance(material, int):
            mesh.materials.append(self.palette[material])
        else:
            for item in self.palette:
                mesh.materials.append(item)
            mesh.polygons.foreach_set("material_index", np.ascontiguousarray(material, dtype="i"))
        return mesh

    def put(self, key, layer, mesh, kind, source, center):
        data = self.style.bpy.data
        ob = data.objects.new(key, mesh)
        data.collections[self.style.G[layer]].objects.link(ob)
        ob.location = center
        ob["uid"] = key
        ob["source"] = source
        ob["cls"] = kind
        ob.color = self.style.evidence(layer)
        return ob

    def add_surface(self, surface):
        heights = shared_heights(surface)
        for tile in surface_tiles(surface, heights):
            prefix = self.style.G[tile.layer][:2]
            key = f"{prefix}_{tile.level_index:02}_{tile.y:03}_{tile.x:03}"
            mesh = self.mesh(key, tile.vertices, tile.faces, tile.material)
            ob = self.put(key, tile.layer, mesh, tile.kind, tile.source, (0, 0, 0))
            ob["evidence"] = "land.npz"
            ob["tile_xy"] = [int(tile.x), int(tile.y)]
        shore_count = 0
        for key, layer, source, faces in shore_tiles(surface, heights):
            vertices, ids = np.unique(faces.reshape(-1, 3), axis=0, return_inverse=True)
            # Sidewalls have no observed material.
            mesh = self.mesh(key, vertices, ids.reshape(-1, 3), 0)
            ob = self.put(key, layer, mesh, "shore", source, (0, 0, 0))
            ob["evidence"] = "land.npz"
            ob["role"] = "water_land_seam"
            shore_count += len(faces)
        self.style.C.scene["shore_faces"] = shore_count

    def solid_mesh(self, row, solids):
        kind, name = row["cls"], row["mesh"]
        material = {"building": 1, "tree": 3, "vehicle": 7}[kind]
        if kind == "vehicle":
            from triangulate import stable_faces

            asset = self.style.P / "assets/vehicles" / (name + ".npz")
            assert digest(asset) == row["asset"]
            with np.load(asset) as data:
                vertices = data["v"]
                faces, changes = stable_faces(vertices, data["f"])
            self.style.C.scene["retessellated_" + name] = json.dumps(changes)
        else:
            vertices, faces = solids[name + "v"], solids[name + "f"]
        return self.mesh(name, vertices, faces, material)

    def add_solids(self, inventory, solids):
        # The cache belongs to one assembly. Avoid cross-scene Blender datablock reuse.
        cache = {}
        for row in inventory:
            kind, key, name = row["cls"], row["id"], row["mesh"]
            layer = {"building": 0, "tree": 2, "vehicle": 1}[kind]
            layer = {"review": 9, "candidate": 10}.get(row["status"], layer)
            if name not in cache:
                cache[name] = self.solid_mesh(row, solids)
            ob = self.put(
                key, layer, cache[name], kind, row["status"], [*row["center"], row["bottom"]]
            )
            configure_solid(ob, row)


def configure_solid(ob, row):
    if "R" in row:
        from mathutils import Matrix

        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = Matrix(row["R"]).to_quaternion()
    if "template_scale" in row:
        ob.scale = row["template_scale"]
    for part, start, end in row.get("vertex_groups", []):
        ob.vertex_groups.new(name=part).add(list(range(start, end)), 1.0, "REPLACE")
    ob["evidence"] = "inventory.json#" + row["id"]
    ob["exists_confirmed"] = row["status"] != "candidate"
    ob["reason"] = str(row.get("review", ""))
    for field in OBJECT_FIELDS:
        if field in row:
            value = row[field]
            ob[field] = json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
    if row["cls"] == "tree":
        ob["max_diameter_m"] = 2 * max(row["radii"])
        ob.pass_index = int(row["parent_patch"])
        ob["树群编号"] = int(row["parent_patch"])
    if row["cls"] == "vehicle":
        ob["yaw_axis_deg"] = row["yaw"]
        ob["heading"] = "front/back ambiguous"


def write_scene(style, path, site, batch):
    with np.load(path / "land.npz") as data:
        surface = dict(data)
    validate_surface(surface)
    template = style.P / "releases/v5-01/viewport.blend"
    style.bpy.ops.wm.open_mainfile(filepath=str(template), load_ui=True)
    scene = style.C.scene
    for ob in list(scene.objects):
        style.bpy.data.objects.remove(ob, do_unlink=True)
    writer = SceneWriter(style)
    set_metadata(scene, site, batch, path, style.P)
    writer.add_surface(surface)
    with np.load(path / "solids.npz") as solids:
        writer.add_solids(read(path / "inventory.json"), solids)
    style.C.view_layer.update()
    style.write(path / "Scene.blend")
    print(site, "saved", len(scene.objects), flush=True)
