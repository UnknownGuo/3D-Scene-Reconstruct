"""Install editable display crowns while keeping the registered stems and RT envelope."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import cos, pi, sin
from pathlib import Path
import sys, os

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import numpy as np


MATERIALS = ('28492c', '365738', '3b6640', '547847')
MIN_CLEARANCE = 2.
MAX_STEM_INSET = .65
MAX_SCALE_RATIO = 2.65
PHYSICAL_KINDS = {'building', 'bridge', 'pier', 'vehicle', 'other', 'shrub'}


def object_matrix(obj):
    if obj.parent is None:
        return obj.matrix_basis.copy()
    return object_matrix(obj.parent) @ obj.matrix_parent_inverse @ obj.matrix_basis


def change_display_geometry(obj, mesh, matrix):
    original = object_matrix(obj)
    child_transforms = [(child, child.matrix_parent_inverse.copy()) for child in obj.children]
    obj.data = mesh
    if obj.parent is None:
        obj.matrix_basis = matrix
    else:
        obj.matrix_basis = (object_matrix(obj.parent) @ obj.matrix_parent_inverse).inverted() @ matrix
    inverse_new = object_matrix(obj).inverted()
    for child, child_parent_inverse in child_transforms:
        child.matrix_parent_inverse = inverse_new @ original @ child_parent_inverse


def color(hexadecimal):
    raw = [v/255. for v in bytes.fromhex(hexadecimal)]
    return tuple((v + .055) ** 2.4 / 1.055 ** 2.4 if v > .04045 else v / 12.92 for v in raw) + (1.,)


def mesh_from_prototype(v, faces, palette, metadata, material_index):
    mesh = bpy.data.meshes.new('Poly Haven · ' + metadata['id'] + ' · natural crown')
    mesh.from_pydata(v.tolist(), [], faces.tolist())
    mesh.update()
    for n, tone in enumerate(MATERIALS):
        mat = bpy.data.materials.new(f'Broadleaf foliage {n + 1}')
        mat.diffuse_color = color(tone)
        mat.roughness = .84
        mat.use_nodes = True
        shader = mat.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Base Color'].default_value = mat.diffuse_color
        shader.inputs['Roughness'].default_value = mat.roughness
        mat['radio_material'] = 'field_canopy'
        mat['material_basis'] = 'visual proxy'
        mesh.materials.append(mat)
    mesh.polygons.foreach_set('material_index', palette.astype(np.int32))
    mesh.polygons.foreach_set('use_smooth', np.ones(len(faces), np.bool_))
    for name, code in (('source_code', 1), ('radio_class', material_index),
                       ('region_id', 1), ('surface_role', 0)):
        attr = mesh.attributes.new(name, 'INT', 'FACE')
        attr.data.foreach_set('value', np.full(len(faces), code, dtype=np.int32))
    mesh['evidence_slots'] = [1] * len(MATERIALS)
    mesh['license'] = metadata['license']
    mesh['provider'] = metadata['provider']
    mesh['source_asset_url'] = metadata['page']
    mesh['source_asset_sha256'] = metadata['source_sha256']
    return mesh


class NewBounds:
    def __init__(self,path,expected):
        with np.load(path,allow_pickle=False) as z:
            if str(z['terrain_sha'])!=expected:raise ValueError('stale terrain')
            self.origin=z['origin'];self.step=float(z['step']);self.heights=z['heights'];self.dimensions=np.array(self.heights.shape[::-1])
    def max_height(self, bbox):
        lower, upper = (bbox[:, :2] - self.origin) / self.step
        if np.any(lower < 0.) or np.any(upper > self.dimensions):
            return None
        x0, y0 = np.maximum(np.floor(lower - 1e-8).astype(int), 0)
        x1, y1 = np.minimum(np.floor(upper + 1e-8).astype(int) + 1, self.dimensions)
        if x0 == x1 or y0 == y1:
            return None
        cap = float(self.heights[y0:y1, x0:x1].max())
        return cap if np.isfinite(cap) else None


def fit_crown(v, bvh, tree, stems, terrain, obstacle_bounds, prior, azimuth):
    old = np.array(tree['bbox_m'], np.float64)
    span = np.ptp(old, axis=0)
    if len(stems) == 0:
        return None, 'missing_registered_stem'
    feet = np.array([np.asarray(x['bbox_m'], dtype=np.float64) for x in stems])
    upper_support = feet[:, 1, 2]
    anchors = feet.mean(axis=1)[:, :2]
    if np.any(span < .12):
        return None, 'small_or_invalid_crown'
    target_clearance = MIN_CLEARANCE
    centre = old.mean(axis=0)[:2]
    deficits = Counter()
    for xy_factor in (.93, .81, .72):
        for ix in range(12):
            theta = (azimuth + ix * 5 * pi / 6) % (2 * pi)
            rotation = np.array([[cos(theta), -sin(theta)], [sin(theta), cos(theta)]])
            xy = v[:, :2] @ rotation.T
            source_plan = np.ptp(xy, axis=0)
            requested = np.full(2, np.min(span[:2] * xy_factor / source_plan))
            if np.min(requested * source_plan / span[:2]) < .63:
                deficits['plan_coverage'] += 1
                continue
            xy_mid = (xy.max(axis=0) + xy.min(axis=0)) * .5
            centre_at = (xy - xy_mid) * requested
            span_shift = (1. - xy_factor) * .45 * span[:2]
            for sx, sy in ((0., 0.), (-1., 0.), (1., 0.), (0., -1.), (0., 1.),
                           (-.8, -.8), (-.8, .8), (.8, -.8), (.8, .8)):
                offset = centre + np.array([sx, sy]) * span_shift
                xy_at = centre_at + offset
                b = np.vstack([xy_at.min(0), xy_at.max(0)])
                ground = terrain.max_height(b)
                if ground is None:
                    deficits['missing_ground'] += 1
                    continue
                lower = max(float(old[0, 2]), ground + target_clearance + .005)
                scale_z = (old[1, 2] - lower) / v[:, 2].max()
                if scale_z <= 0 or max(*requested, scale_z) / min(*requested, scale_z) > MAX_SCALE_RATIO:
                    deficits['crown_distortion_or_terrain_clearance'] += 1
                    continue
                if scale_z * v[:, 2].max() < .65 * span[2]:
                    deficits['crown_vertical_coverage'] += 1
                    continue
                # Non-overlapping boxes conservatively exclude nearby physical solids.
                bounds = np.c_[b, [lower, old[1, 2]]]
                if np.any(b[0] < old[0, :2]) or np.any(b[1] > old[1, :2]):
                    raise ValueError('The fitted crown left the protected XY area')
                overlap = ((bounds[1] > obstacle_bounds[:, 0, :] + .005) &
                           (bounds[0] < obstacle_bounds[:, 1, :] - .005)).all(axis=1)
                if overlap.any():
                    deficits['nearby_physical_solid'] += 1
                    continue
                local_anchors = ((anchors - offset) @ np.diag(1 / requested) + xy_mid) @ rotation
                depths = []
                for xy_anchor, top in zip(local_anchors, upper_support):
                    hit, _, _, _ = bvh.ray_cast(Vector((*xy_anchor, -.02)), Vector((0, 0, 1)))
                    if hit is None:
                        break
                    depths.append(float(lower + hit.z * scale_z - top))
                if (len(depths) != len(stems) or max(depths) > min(2.25, .40 * span[2]) or
                        min(depths) < -MAX_STEM_INSET):
                    deficits['legacy_stem_to_crown_contact'] += 1
                    continue
                extension = [max(0., x + .018) for x in depths]
                add_boxes = feet.copy()
                add_boxes[:, 0, 2] = upper_support
                add_boxes[:, 1, 2] += extension
                any_hit = any(((obstacle_bounds[:, 0] < box[1] - .005) &
                               (obstacle_bounds[:, 1] > box[0] + .005)).all(axis=1).any()
                              for box, delta in zip(add_boxes, extension) if delta > 0.)
                if any_hit:
                    deficits['stem_extension_solid_overlap'] += 1
                    continue
                affine = np.eye(4, dtype=np.float64)
                affine[:2, :2] = np.diag(requested) @ rotation
                affine[:2, 3] = offset - xy_mid * requested
                affine[2, 2] = scale_z
                affine[2, 3] = lower
                return dict(matrix=affine.tolist(), clearance_lower_bound_m=lower-ground,
                            terrain_upper_bound_m=ground, prior_clearance_m=prior,
                            target_clearance_m=target_clearance, stem_join_offset_m=depths,
                            stem_extension_m=dict(zip((r['id'] for r in stems), extension)),
                            bbox_m=bounds.tolist(), azimuth_rad=theta,
                            scale=(float(requested[0]), float(requested[1]), scale_z)), None
    return None, ' | '.join(reason for reason, n in deficits.most_common(3))


def read_qa(path):
    data = json.loads(path.read_text())
    return {k: float(row['seat']['clearance_m']) for k, row in data['objects'].items()
            if 'seat' in row and row['seat'].get('clearance_m') is not None}


def replace(scene,manifest,here,root,extras):
    site=manifest['site'];args_sample=here/'upper.npz'; bounds=NewBounds(args_sample,manifest['entities']['Terrain']['source_hash'])
    prior=read_qa(Path(os.environ['P'])/'objects/runs/final4h/qa'/(site+'_trees.json'))
    tiles=[]
    for path in sorted((root/'trees/ready').glob('*.crown.npz')):
        with np.load(path,allow_pickle=False)as z:
            v=z['v'];f=z['f'];palette=z['color_index'];meta=json.loads(str(z['meta']))
        assert meta['check']['closed'] and not meta['check']['intersect']
        data=mesh_from_prototype(v,f,palette,meta,manifest['material_names'].index('canopy'))
        for slot in data.materials:slot['evidence_code']=1
        bvh=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
        tiles.append((v,bvh,data,meta))
    assert 3<=len(tiles)<=5
    solids=np.asarray([x['bbox_m'] for x in manifest['objects'] if x['kind'] in PHYSICAL_KINDS]+extras,dtype=np.float64).reshape(-1,2,3)
    by_parent = defaultdict(list)
    trees = [row for row in manifest['objects'] if row['kind'] == 'canopy']
    for row in manifest['objects']:
        if row['kind'] == 'trunk':
            by_parent[manifest['entities'][row['entity']]['meta'].get('parent')].append(row)
    label = bpy.data.materials.get('来源 1 · inferred')
    if label is None:
        raise ValueError('Expected the inferred evidence material from the frozen schema')
    decisions = {}
    for item in trees:
        tag = item['id']
        canopy = scene.objects.get(tag)
        evidence = scene.objects.get('EV_' + tag)
        if canopy is None or evidence is None or canopy.get('kind') != 'canopy':
            raise ValueError(f'Incomplete source object pairing for {tag}')
        if tag not in prior:
            decisions[tag] = dict(status='fallback', reason='missing_prior_clearance')
            continue
        az = int.from_bytes(sha256(tag.encode()).digest()[:2], 'big') / 65536. * pi * 2
        span=np.ptp(item['bbox_m'],axis=0)
        def shape_score(tile):
            size=np.ptp(tile[0],axis=0); diff=np.log(np.maximum(1.e-6,span)/np.maximum(.0001,size));return np.std(diff)+.045*abs(diff.mean())
        quality=[];tried=[];fit=None
        for v,bvh,data,meta in sorted(tiles,key=shape_score):
            fit,failure=fit_crown(v,bvh,item,by_parent[tag],bounds,solids,prior[tag],az)
            tried.append([meta['id'],failure])
            if fit is not None:break
        if fit is None:
            decisions[tag]=dict(status='fallback',reason=failure,tried=tried);continue
        fit.update(prototype=meta['id'],tried=tried,original_box=item['bbox_m'],source_sha=meta['source_sha256'])
        matrix = Matrix(fit['matrix'])
        for obj in (canopy, evidence):
            children = {x.name: np.asarray(object_matrix(x), dtype=np.float64) for x in obj.children}
            change_display_geometry(obj, data, matrix)
            for child in obj.children:
                drift = np.max(np.abs(np.asarray(object_matrix(child)) - children[child.name]))
                if drift > .0008:
                    raise ValueError(f'Trunk moved after crown replacement {obj.name}/{child.name}: {drift}')
            obj['display_geometry_source'] = 'inferred'
            obj['display_template'] = meta['id']
            obj['original_rt_shape'] = item['shape_id']
            obj['lower_clearance_m'] = fit['clearance_lower_bound_m']
        for slot in evidence.material_slots:
            slot.link = 'OBJECT'
            slot.material = label
        for record in by_parent[tag]:
            stem_id = record['id']
            extend = fit['stem_extension_m'][stem_id]
            if extend <= 0.:
                continue
            z0 = record['bbox_m'][0][2]
            height = record['bbox_m'][1][2] - z0
            s = 1. + extend / height
            reach = Matrix.Identity(4)
            reach[2][2] = s
            reach[2][3] = z0 * (1. - s)
            for obj_name in (stem_id, 'EV_' + stem_id):
                stem = scene.objects.get(obj_name)
                if stem is None:
                    raise ValueError(f'Missing stem display object {obj_name}')
                change_display_geometry(stem, stem.data, reach @ object_matrix(stem))
                stem['display_geometry_source'] = 'inferred'
                stem['display_stem_extension_m'] = extend
                stem['original_rt_shape'] = record['shape_id']
        decisions[tag] = dict(status='display_candidate', **fit)
    active = [row for row in decisions.values() if row['status'] == 'display_candidate']
    info=dict(site=site,total=len(trees),replaced=len(active),fallbacks=len(trees)-len(active),reasons=Counter(x['reason']for x in decisions.values() if x['status']=='fallback'),usage=Counter(x['prototype'] for x in active),min_clearance=min([x['clearance_lower_bound_m']for x in active],default=None),rt='base crown envelope',source='inferred shape fit; not species identification')
    (here/'trees.json').write_text(json.dumps(dict(summary=info,objects=decisions),indent=1,allow_nan=False))
    print('TREES',info,flush=True)
    return info
