"""Cold-open audit of the actual display assets, labels, supports and unchanged RT trees."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_tree_detail import object_matrix, TerrainBound, MIN_CLEARANCE

POSITION_TOLERANCE = .0008


def points(obj):
    local = np.empty((len(obj.data.vertices), 3), np.float32)
    obj.data.vertices.foreach_get('co', local.ravel())
    pose = np.asarray(object_matrix(obj), dtype=np.float64)
    return local.astype(np.float64) @ pose[:3, :3].T + pose[:3, 3]


def box(vertices):
    return np.vstack((vertices.min(0), vertices.max(0)))


def max_error(left, right):
    return float(np.abs(np.asarray(left) - np.asarray(right)).max())


def read_reference(path):
    with path.open('rb') as ply:
        headers = [ply.readline().strip().split() for _ in range(9)]
        if headers[0] != [b'ply'] or headers[-1] != [b'end_header']:
            raise ValueError(f'Unexpected frozen PLY {path}')
        return np.fromfile(ply, dtype='<f4', count=3 * int(headers[2][-1])).reshape(-1, 3)


def require(test, key):
    if not test:
        raise ValueError(key)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('reference_manifest', 'sample', 'prototype', 'trace', 'result'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--rt-manifest', type=Path)
    args = cli.parse_args(sys.argv[sys.argv.index('--')+1:])
    scene = bpy.context.scene
    reference = json.loads(args.reference_manifest.read_text())
    trace = json.loads(args.trace.read_text())
    with np.load(args.prototype, allow_pickle=False) as src:
        proto_vertices, proto_faces = src['v'], src['f']
        proto_meta = json.loads(str(src['meta']))
    proto_bvh = BVHTree.FromPolygons(proto_vertices.tolist(), proto_faces.tolist(), all_triangles=True)
    terrain = TerrainBound(args.sample, reference['entities']['Terrain']['source_hash'])
    rows = {x['id']: x for x in reference['objects'] if x['kind'] in {'canopy', 'trunk'}}
    floor = []
    stem_extension = {}
    validated_meshes = set()
    edited_datablocks = set()
    require(scene['site'] == reference['site'] == trace['summary']['site'], 'site identity')
    expected_crowns = {k for k, x in rows.items() if x['kind'] == 'canopy'}
    require(expected_crowns == set(trace['objects']), 'preserved source tree roster')
    stats = dict(placement=0., source_trunk=0., evidence_view=0., stem_contact=0., prior_crown=0.)
    for tag, candidate in trace['objects'].items():
        baseline = rows[tag]
        old_box = np.asarray(baseline['bbox_m'], np.float64)
        visual = scene.objects.get(tag)
        evidence = scene.objects.get('EV_' + tag)
        require(visual is not None and evidence is not None, tag + ' missing canopy/evidence object')
        require(visual.get('stable_id') == tag and evidence.get('stable_id') == tag, tag + ' stable IDs')
        require(visual.data == evidence.data, tag + ' evidence mesh sharing')
        at = points(visual)
        ev_error = max_error(points(evidence), at)
        stats['evidence_view'] = max(stats['evidence_view'], ev_error)
        require(ev_error <= POSITION_TOLERANCE, tag + ' evidence transform')
        if candidate['status'] == 'fallback':
            frozen = read_reference(args.reference_manifest.parent / baseline['mesh'])
            error = max_error(frozen, at)
            stats['prior_crown'] = max(stats['prior_crown'], error)
            require(error <= POSITION_TOLERANCE, tag + ' preserved fallback geometry')
            require('display_template' not in visual, tag + ' fallback source')
            continue
        edited_datablocks.add(visual.data.name)
        for obj in [visual, evidence]:
            require(obj.get('display_geometry_source') == 'inferred', obj.name + ' missing inference tag')
            require(obj.get('original_rt_shape') == baseline['shape_id'], obj.name + ' RT shape provenance')
            require(obj.get('display_template') == proto_meta['id'], obj.name + ' missing prototype source tag')
            require(obj.get('physical_material') == 'canopy', obj.name + ' physical material')
        require(all(slot.material.name == '来源 1 · inferred' for slot in evidence.material_slots),
                tag + ' evidence materials')
        if visual.data.name not in validated_meshes:
            validated_meshes.add(visual.data.name)
            mesh = visual.data
            for name in ('source_code', 'region_id', 'surface_role', 'radio_class'):
                require(mesh.attributes.get(name) is not None, 'prototype missing ' + name)
            local = np.empty((len(mesh.vertices), 3), np.float32)
            mesh.vertices.foreach_get('co', local.ravel())
            faces = np.empty((len(mesh.polygons), 3), np.int32)
            mesh.polygons.foreach_get('vertices', faces.ravel())
            require(np.array_equal(local, proto_vertices) and np.array_equal(faces, proto_faces), 'prototype contents')
            require(mesh.get('source_asset_sha256') == proto_meta['source_sha256'], 'prototype asset checksum')
        ab = box(at)
        error = max_error(ab, candidate['bbox_m'])
        stats['placement'] = max(stats['placement'], error)
        require(error <= POSITION_TOLERANCE, tag + ' persisted bounds')
        require(np.all(ab[0, :2] >= old_box[0, :2] - POSITION_TOLERANCE) and
                np.all(ab[1, :2] <= old_box[1, :2] + POSITION_TOLERANCE),
                tag + ' outside the protected old crown XY extent')
        ceiling = terrain.max_height(ab)
        require(ceiling is not None, tag + ' missing terrain under actual crown')
        clearance = float(ab[0, 2] - ceiling)
        floor.append(clearance)
        require(clearance >= MIN_CLEARANCE, tag + ' insufficient verified net clearance')
        require(abs(clearance - candidate['clearance_lower_bound_m']) < POSITION_TOLERANCE,
                tag + ' scene changed relative to stored clearance')
        mat = object_matrix(visual)
        for stem, extension in candidate['stem_extension_m'].items():
            sr = rows[stem]
            stem_extension[stem] = extension
            stem_bounds = np.asarray(sr['bbox_m'], dtype=np.float64)
            anchor = stem_bounds.mean(0)
            anchor[2] = ab[0, 2] - .05
            local = mat.inverted() @ Vector(anchor)
            hit, _, _, _ = proto_bvh.ray_cast(local, Vector((0., 0., 1.)))
            require(hit is not None, tag + ' separated shaft and foliage')
            expected_top = stem_bounds[1, 2] + extension
            delta = (mat @ hit).z - expected_top
            stats['stem_contact'] = max(stats['stem_contact'], float(delta))
            require(delta <= .002, tag + ' actual stem does not reach crown')
    for tag, baseline in rows.items():
        if baseline['kind'] != 'trunk':
            continue
        main, ev = (scene.objects.get(tag), scene.objects.get('EV_' + tag))
        require(main is not None and ev is not None, tag + ' missing trunk/evidence object')
        require(main.get('stable_id') == tag and ev.get('stable_id') == tag, tag + ' trunk identity')
        ref = read_reference(args.reference_manifest.parent / baseline['mesh']).astype(np.float64)
        delta = stem_extension.get(tag, 0.)
        if delta > 0:
            z0, z1 = np.asarray(baseline['bbox_m'])[:, 2]
            ref[:, 2] += delta * (ref[:, 2] - z0) / (z1 - z0)
            require(main.get('display_geometry_source') == 'inferred', tag + ' modified stem inference')
            require(main.get('original_rt_shape') == baseline['shape_id'], tag + ' original trunk RT shape reference')
        actual = points(main)
        err = max(max_error(actual, ref), max_error(points(ev), ref))
        stats['source_trunk'] = max(stats['source_trunk'], err)
        require(err <= POSITION_TOLERANCE, tag + ' persisted root placement/extension')
    rt_manifest = args.rt_manifest or Path(bpy.data.filepath).parent / 'rt' / 'manifest.json'
    rt = json.loads(rt_manifest.read_text())
    current = {x['id']: x for x in rt['objects'] if x['kind'] in {'canopy', 'trunk'}}
    require(current.keys() == rows.keys(), 'RT tree shape roster')
    for tag, prior in rows.items():
        for field in ('tri_sha256', 'xyz_sha256', 'shape_id', 'radio_material'):
            require(current[tag][field] == prior[field], tag + ' RT shape hash or material')
    require(len(edited_datablocks) == int(bool(floor)), 'display data instancing')
    result = dict(site=scene['site'], opened=str(bpy.data.filepath), status='passed', updated=len(floor),
                  assessed=len(expected_crowns), unique_display_crown_meshes=len(edited_datablocks),
                  persisted_min_clearance_m=min(floor, default=None),
                  frozen_terrain_sha256=reference['entities']['Terrain']['source_hash'],
                  current_terrain_sha256=rt['entities']['Terrain']['source_hash'],
                  terrain_validation_scope='frozen partitions under the previous canopy XY bounds',
                  max_deviations_m=stats, rt_tree_shapes_equal=len(rows),
                  prototype_source_hash=proto_meta['source_sha256'])
    args.result.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print('CROWN COLD OPEN', json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
