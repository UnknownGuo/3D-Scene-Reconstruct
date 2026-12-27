"""Apply an evidence-bound face material overlay in an independent Blender file.

Blender invocation: blender -b input.blend --python-exit-code 1 --python apply_blend.py
  -- RECEIPT RT_MATERIAL_LIBRARY OUTPUT_BLEND QA_JSON
Cold readback invocation: blender -b output.blend --python-exit-code 1 --python apply_blend.py
  -- RECEIPT RT_MATERIAL_LIBRARY QA_JSON --verify
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np


FACE_SCHEMA = np.dtype([('group','<i4'),('evidence','u1'),('role','u1'),('material','u1')])
FIELDS=[('region_id','group'),('source_code','evidence'),('surface_role','role'),('radio_class','material')]


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()


def get_face_labels(mesh):
    result=np.empty(len(mesh.polygons),dtype=FACE_SCHEMA)
    for name,field in FIELDS:
        buf=np.empty(len(mesh.polygons),'i4')
        mesh.attributes[name].data.foreach_get('value',buf)
        result[field]=buf
    return result


def geometry_hashes(obj):
    mesh=obj.data
    verts=np.empty((len(mesh.vertices),3),'<f4')
    mesh.vertices.foreach_get('co',verts.ravel())
    saved=np.asarray(obj.matrix_world,dtype='<f4')
    verts=verts @ saved[:3,:3].T + saved[:3,3]
    # Exporter canonicalizes signed zero when storing the reference mesh.
    verts[verts==0]=0
    f=np.empty((len(mesh.polygons),3),'<i4')
    mesh.loops.foreach_get('vertex_index',f.ravel())
    return digest(verts),digest(f)


def lin_srgb(code):
    def linear(x):
        return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4
    return tuple(linear(a/255.) for a in bytes.fromhex(code))+(1.,)


def display_material(name, spec, evidence):
    key='屋面 | '+spec['label_zh']+' | 来源 '+str(evidence)
    mat=bpy.data.materials.get(key)
    if mat:
        return mat
    mat=bpy.data.materials.new(key)
    mat.diffuse_color=lin_srgb(spec['srgb'])
    mat.metallic=.66 if name=='roof_metal' else 0.
    mat.roughness=.38 if name=='roof_metal' else .71
    mat.use_nodes=True
    principled=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    principled.inputs['Base Color'].default_value=mat.diffuse_color
    principled.inputs['Metallic'].default_value=mat.metallic
    principled.inputs['Roughness'].default_value=mat.roughness
    mat['radio_material']='field_'+name
    mat['evidence_code']=int(evidence)
    mat['measurement']='image_interpretation_engineering_proxy'
    return mat


def bind(aliases, matched, row, library, codes, verify=False):
    mesh=matched.data
    label=get_face_labels(mesh)
    stable=row['id']
    hashes=geometry_hashes(matched)
    if hashes!=(row['world_vertex_sha256'],row['polygon_index_sha256']):
        return dict(id=stable,status='geometry_digest_mismatch',actual_hashes=hashes)
    sel=np.asarray(row['face_indices'],dtype='i8')
    code=codes[row['material']]
    if not len(sel) or sel.min()<0 or sel.max()>=len(label) or len(set(sel))!=len(sel):
        raise ValueError('bad face receipt '+stable)
    slot0=np.empty(len(mesh.polygons),'i4')
    mesh.polygons.foreach_get('material_index',slot0)
    if verify:
        if not np.all(label['material'][sel]==code) or digest(label)!=mesh['face_labels_sha256']:
            raise ValueError('cold material labels mismatch '+stable)
        for polyi in sel:
            m=mesh.materials[slot0[polyi]]
            if m['radio_material']!='field_'+row['material']:
                raise ValueError('cold material slots mismatch '+stable)
            for obj in aliases:
                if obj.get('source_role')==3:
                    slot=obj.material_slots[slot0[polyi]]
                    if slot.link!='OBJECT' or slot.material.name!=f"来源 {label['evidence'][polyi]} · "+str(bpy.context.scene['source_codes'].split(' | ')[label['evidence'][polyi]].split(' ',1)[1]):
                        raise ValueError('cold evidence overrides missing '+stable)
        return dict(id=stable,status='checked',faces=len(sel),material=row['material'],
                    geometry_hashes=hashes,face_labels_sha256=digest(label))
    if digest(label)!=row['face_labels_sha256']:
        return dict(id=stable,status='baseline_label_digest_mismatch',actual_face_labels_sha256=digest(label))
    data_users=[obj for obj in aliases if obj.data==mesh]
    pre_attr=label.copy()
    for old in np.unique(slot0[sel]):
        ii=sel[slot0[sel]==old]
        ev=np.unique(label['evidence'][ii])
        if len(ev)!=1:
            raise ValueError('material slot mixes evidence '+stable)
        flags=[(ob,ob.material_slots[old].material) for ob in data_users if ob.material_slots[old].link=='OBJECT']
        mat=display_material(row['material'],library[row['material']],int(ev[0]))
        new=len(mesh.materials)
        mesh.materials.append(mat)
        for ob, replacement in flags:
            ob.material_slots[new].link='OBJECT'
            ob.material_slots[new].material=replacement
        slot0[ii]=new
    mesh.polygons.foreach_set('material_index',slot0)
    label['material'][sel]=code
    mesh.attributes['radio_class'].data.foreach_set('value',np.ascontiguousarray(label['material'],'i4'))
    mesh['baseline_face_labels_sha256']=row['face_labels_sha256']
    mesh['face_labels_sha256']=digest(label)
    mesh['material_overlay_mode']='visual and material classification, welded geometry'
    for obj in aliases:
        if obj.data!=mesh:
            raise ValueError('building alias mesh unexpectedly independent '+stable)
        obj['roof_material']=row['material']
        obj['roof_material_face_count']=len(sel)
        obj['roof_material_source']='multi-view photo interpretation'
    if geometry_hashes(matched)!=hashes:
        raise ValueError('material overlay changed geometry '+stable)
    unchanged=pre_attr.copy()
    unchanged['material'][sel]=code
    if not np.array_equal(unchanged,get_face_labels(mesh)):
        raise ValueError('material overlay changed other attributes '+stable)
    return dict(id=stable,status='applied',faces=len(sel),material=row['material'],
                geometry_hashes=hashes,face_labels_sha256=digest(label))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('receipt',type=Path)
    parser.add_argument('library',type=Path)
    parser.add_argument('dest',nargs='+',type=Path)
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    if len(a.dest)!=(1 if a.verify else 2):
        parser.error('verify expects report; apply expects output Blender and report')
    receipt=json.loads(a.receipt.read_bytes())
    library=json.loads(a.library.read_bytes())['materials']
    src_codes=bpy.context.scene['radio_material_codes']
    codes={tag.partition(' ')[2]:int(tag.partition(' ')[0]) for tag in src_codes.split(' | ')}
    if bpy.context.scene['site']!=receipt['site']:
        raise ValueError('site mismatch')
    by_id={}
    for obj in bpy.context.scene.objects:
        if obj.type=='MESH' and obj.get('kind')=='building' and obj.get('stable_id'):
            by_id.setdefault(obj['stable_id'],[]).append(obj)
    rows=[]
    for entry in receipt['rows']:
        if entry['status']!='evidence_backed_candidate':
            continue
        aliases=by_id.get(entry['id'])
        if not aliases:
            rows.append(dict(id=entry['id'],status='missing_building'))
            continue
        matched=next((ob for ob in aliases if ob.get('source_role')!=3),aliases[0])
        rows.append(bind(aliases,matched,entry,library,codes,a.verify))
    report=dict(site=receipt['site'],mode='verify' if a.verify else 'apply',input=bpy.data.filepath,
                checked_buildings=len(rows),updated_buildings=sum(r['status']=='applied' for r in rows),
                checks=rows,receipt_sha256=hashlib.sha256(a.receipt.read_bytes()).hexdigest())
    if not a.verify:
        if a.dest[0].exists() or a.dest[0].resolve()==Path(bpy.data.filepath).resolve():
            raise ValueError('refuse to overwrite existing Blender')
        a.dest[0].parent.mkdir(parents=True,exist_ok=True)
        bpy.context.scene['roof_material_receipt_sha256']=report['receipt_sha256']
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.wm.save_as_mainfile(filepath=str(a.dest[0]),compress=True)
    a.dest[-1].parent.mkdir(parents=True,exist_ok=True)
    a.dest[-1].write_text(json.dumps(report,ensure_ascii=False,indent=1)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='checks'},ensure_ascii=False))


if __name__=='__main__':
    main()
