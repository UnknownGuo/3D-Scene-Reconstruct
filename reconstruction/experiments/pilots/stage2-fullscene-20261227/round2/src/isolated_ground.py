"""Rebind a verified terrain candidate to a complete frozen scene, preserving other meshes."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import shutil

import numpy as np
from rtmodel import FACETS, derive, digest, emit_xml, stats_of_area, storemesh, validate_xml


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + '\n')


def evidence(area, codes, names):
    weights = np.bincount(codes,weights=area,minlength=len(names))
    count = np.bincount(codes,minlength=len(names))
    return {'faces':dict(zip(names,count.tolist())), 'area_fraction':dict(zip(names,(weights/weights.sum()).tolist()))}


def run(source, candidate, output):
    if output.exists():
        raise FileExistsError(output)
    staging = output.with_name('.'+output.name+'.assembling')
    dst = staging/'rt'
    rt = source/'rt'
    meta = json.loads((rt/'manifest.json').read_text())
    audit = json.loads((candidate/'audit.json').read_text())
    if (audit['site'] != meta['site'] or audit['source_sha256'] != meta['entities']['Terrain']['source_hash']
            or audit['candidate_sha256'] != sha(candidate/'Terrain.npz')
            or audit['internal_open_edges'] != 0 or audit['non_manifold_edges'] != 0
            or sha(rt/'faces.bin') != meta['face_hash']):
        raise ValueError('Terrain or source binding mismatch')
    materials = json.loads((rt/'materials.json').read_text())
    names, evidence_names = meta['material_names'], meta['source_labels']
    with np.load(candidate/'Terrain.npz',allow_pickle=False) as a:
        v,f = a['v'].astype('<f4'),a['f'].astype('<i4')
        v[v==0] = 0.
        attrs = np.empty(len(f),FACETS)
        for key, name in [('material','mat'),('evidence','evidence'),('group','groups')]:
            attrs[key] = a[name]
        attrs['role'] = 0
    if len(f) != audit['faces_after'] or len(v) != audit['vertices_after']:
        raise ValueError('Terrain counts mismatch')

    dst.mkdir(parents=True)
    for filename in ['geo.py','geo_transform.json','scene_tools.py','rtmodel.py','contrast.py',
                     '__init__.py','README.md','materials.json']:
        shutil.copyfile(rt/filename,dst/filename)
    (dst/'meshes').mkdir()
    terrain = {'file':'topology/Terrain.ply','id':'Terrain',**storemesh(dst/'topology/Terrain.ply',v,f)}
    area = stats_of_area(v,f)
    terrain['bbox_m'] = [v.min(0).tolist(),v.max(0).tolist()]
    terrain['evidence'] = evidence(area, attrs['evidence'],evidence_names)
    items = []
    properties = {'material':attrs['material'],'evidence':attrs['evidence'],
                  'groups':attrs['group'],'role':attrs['role']}
    old = np.memmap(rt/'faces.bin',dtype=FACETS,mode='r')
    count = 0
    with (dst/'faces.bin').open('wb') as labels:
        for mat in np.unique(attrs['material']):
            mat = int(mat)
            name = names[mat]
            oid = 'Terrain_'+name
            suffix = 'meshes/'+oid+'.ply'
            selected = np.flatnonzero(attrs['material']==mat).astype('<i4')
            vv,ff,orig = derive(v,f,selected)
            tags = attrs[selected]
            tags.tofile(labels)
            properties[oid+'_index'] = orig
            properties[oid+'_faces'] = selected
            row = dict(id=oid, entity='Terrain',kind='terrain',mesh=suffix,material=name,
                       radio_material='field_'+name,shape_id='mesh-'+oid,
                       evidence=evidence(area[selected],tags['evidence'],evidence_names),
                       bbox_m=[vv.min(0).tolist(),vv.max(0).tolist()],
                       surface_m2=float(area[selected].sum()),face_start=count,face_labels_sha256=digest(tags),
                       prototype=None,assembly='stage2_ground_candidate',edge_diffraction=False,
                       **storemesh(dst/suffix,vv,ff))
            items.append(row)
            count += len(selected)
        for item in meta['objects']:
            if item['kind']=='terrain':
                continue
            start = item['face_start']
            tag = old[start:start+item['faces']]
            if digest(tag) != item['face_labels_sha256']:
                raise ValueError(('Frozen object tags changed',item['id']))
            tag.tofile(labels)
            shutil.copyfile(rt/item['mesh'],dst/item['mesh'])
            items.append(dict(item,face_start=count))
            count += item['faces']

    np.savez(dst/'topology/surface.npz', **properties)
    shutil.copyfile(rt/'topology/prototypes.npz',dst/'topology/prototypes.npz')
    bounding = np.asarray([r['bbox_m'] for r in items])
    summary = meta['entities']['Terrain']
    summary.update(source_hash=audit['candidate_sha256'],faces=terrain['faces'],vertices=terrain['vertices'],
        assembly='stage2_ground_candidate',evidence=terrain['evidence'],bbox_m=terrain['bbox_m'],
        children=[item['id'] for item in items if item['kind']=='terrain'],
        primary=names[int(np.bincount(attrs['material'],weights=area,minlength=len(names)).argmax())])
    summary['meta']['method'] = 'Stage 2 guarded vector smoothing and adaptive constrained Delaunay terrain'
    meta.update(terrain=terrain,objects=items,object_count=len(items),faces=count,face_count=count,
        face_hash=sha(dst/'faces.bin'),terrain_index_sha256=sha(dst/'topology/surface.npz'),
        bbox_m=[bounding[:,0].min(0).tolist(),bounding[:,1].max(0).tolist()],
        acceptance='Engineering candidate. Support tested against frozen footprints. Stage 2 approval pending.')
    meta['frozen_input_assembly_receipts'] = meta.pop('assembly_receipts',{})
    if 'decision_terrain_replay' in meta:
        meta['frozen_input_decision_terrain_replay'] = meta.pop('decision_terrain_replay')
    if 'building_decision_sha256' in meta:
        meta['frozen_input_building_decision_sha256'] = meta.pop('building_decision_sha256')
    meta['frozen_input_manifest_sha256'] = sha(rt/'manifest.json')
    meta['ground_candidate_audit_sha256'] = sha(candidate/'audit.json')
    emit_xml(dst,items,materials)
    validate_xml(dst,items)
    save(dst/'manifest.json',meta)
    save(staging/'load_options.json',{'xml':'rt/scene.xml','merge_shapes':False,
         'path_solver':meta['solver_options'],'scene_sha256':sha(dst/'scene.xml'),'manifest_sha256':sha(dst/'manifest.json')})
    shutil.copyfile(candidate/'audit.json',staging/'terrain_audit.json')
    staging.rename(output)
    print(meta['site'], 'exports', len(items), 'shapes and', count, 'triangles',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('frozen_scene','terrain_candidate','output'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    run(args.frozen_scene,args.terrain_candidate,args.output)