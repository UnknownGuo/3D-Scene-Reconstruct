"""Normalize a cached glTF fixture as a metric Blender prototype with packed textures."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from polyhaven_cache import load_cache


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cached', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--front-deg', type=float, required=True)
    cli.add_argument('--material', action='append', default=[])
    args = cli.parse_args(sys.argv[sys.argv.index('--') + 1:])
    source = load_cache(args.cached)
    if source['format'] != 'gltf':
        raise ValueError('Expected a glTF package in the asset cache')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.cached / source['entry']))
    objects = [ob for ob in bpy.context.scene.objects if ob.type == 'MESH']
    if not objects:
        raise ValueError('Downloaded file contains no template meshes')
    for ob in objects:
        old = ob.matrix_world.copy()
        ob.parent = None
        ob.matrix_basis = Matrix.Identity(4)
        ob.data.transform(Matrix.Rotation(np.deg2rad(args.front_deg), 4, 'Z') @ old)
    bpy.ops.object.select_all(action='DESELECT')
    for ob in objects:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    asset = bpy.context.view_layer.objects.active
    asset.name = source['id']
    mesh = asset.data
    mesh.name = source['id'] + '_normalized'
    geom = bmesh.new()
    geom.from_mesh(mesh)
    bmesh.ops.remove_doubles(geom, verts=list(geom.verts), dist=.00005)
    bmesh.ops.dissolve_degenerate(geom, edges=list(geom.edges), dist=.00005)
    bmesh.ops.recalc_face_normals(geom, faces=list(geom.faces))
    topology = dict(open_edges=sum(len(edge.link_faces) == 1 for edge in geom.edges),
                    nonmanifold_edges=sum(len(edge.link_faces) > 2 or not edge.link_faces for edge in geom.edges),
                    loose_vertices=sum(not vertex.link_edges for vertex in geom.verts),
                    degenerates=sum(face.calc_area() < 1.e-12 for face in geom.faces))
    geom.to_mesh(mesh)
    geom.free()
    mesh.update()
    verts = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get('co', verts.ravel())
    if not np.isfinite(verts).all() or topology['loose_vertices'] or topology['degenerates']:
        raise ValueError('Unexpected fixture geometry defects')
    lower, upper = verts.min(0), verts.max(0)
    origin = (lower + upper) / 2.
    origin[2] = lower[2]
    mesh.transform(Matrix.Translation(Vector(-origin)))
    materials = dict(x.split('=', 1) for x in args.material)
    groups = {}
    for slot in asset.material_slots:
        if slot.material is None or slot.material.name not in materials:
            raise ValueError('Unregistered physical material for an imported face group')
        row = slot.material
        row['physical_material_proxy'] = materials[row.name]
        groups[row.name] = materials[row.name]
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.
    scene.unit_settings.length_unit = 'METERS'
    asset['provider'] = source['provider']
    asset['source_url'] = source['page']
    asset['asset_license'] = source['license']
    asset['geometry_source'] = 'inferred external visual template'
    topology_class = 'closed_surface' if not any(topology.values()) else 'open_or_mixed_visual_asset'
    asset['surface_registration'] = topology_class
    asset['rt_export_status'] = 'unregistered'
    asset['unmodified_dimensions_m'] = np.ptp(verts, axis=0).tolist()
    bpy.ops.file.pack_all()
    external = [im.name for im in bpy.data.images if im.source == 'FILE' and im.packed_file is None]
    if external:
        raise ValueError(f'Texture pack failed for {external}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output), compress=True)
    mesh.calc_loop_triangles()
    with args.output.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    report = dict(source=source, prototype_sha256=digest, dimensions_m=np.ptp(verts, axis=0).tolist(),
                  origin='bottom-center', up='+Z', front='+Y', source_front_rotation_deg=args.front_deg,
                  material_proxies=groups, topology=topology, surface_registration=topology_class,
                  vertices=len(mesh.vertices), triangles=len(mesh.loop_triangles),
                  packed_file_images=sum(bool(im.packed_file) for im in bpy.data.images),
                  placement_status='source catalog only; no photo-confirmed match in a delivered scene')
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
