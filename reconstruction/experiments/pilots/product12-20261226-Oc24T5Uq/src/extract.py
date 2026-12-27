"""Blender native import, including hidden evidence layers. Never edits the source."""
from pathlib import Path
import bpy, json,numpy as np,sys,hashlib
import os
s=sys.argv[-1];out=Path(os.environ['P'])/'inputs'/s;out.mkdir(exist_ok=True,parents=True)
scene=bpy.context.scene
def convert(x):
    if isinstance(x,(float,str,bool,int)):return x
    if hasattr(x,'to_dict'):return x.to_dict()
    if hasattr(x,'to_list'):return x.to_list()
    return str(x)
def props(x):return {k:convert(v)for k,v in x.items()if k!='_RNA_UI'}
def arr(seq,key,typ,dim):
    a=np.empty(dim*len(seq),dtype=typ)
    if len(seq):seq.foreach_get(key,a)
    return a.reshape(-1,dim) if dim!=1 else a
fp=Path(bpy.data.filepath)
with fp.open('rb')as fi:
    sha=hashlib.sha256(fi.read()).hexdigest()
layers={v.name:set(o.name for o in v.objects)for v in scene.view_layers}
q=dict(file=str(fp),sha256=sha,unit=scene.unit_settings.scale_length,props=props(scene),layers=list(layers),objects=[])
z={}
for j,o in enumerate(sorted(scene.objects,key=lambda x:x.name)):
    if o.type!='MESH':continue
    mesh=o.data;mesh.calc_loop_triangles()
    key='o%05d'%j;tf=np.array(o.matrix_world);m=mesh.loop_triangles
    V=arr(mesh.vertices,'co',np.float32,3).astype(np.float64)
    X=V@tf[:3,:3].T+tf[:3,3];f=arr(m,'vertices',np.int32,3)
    ix=arr(m,'polygon_index',np.int32,1)
    z[key+'_v']=X;z[key+'_f']=f;z[key+'_m']=arr(mesh.polygons,'material_index',np.int32,1)[ix]
    z[key+'_matrix']=tf
    fields={}
    for a in mesh.attributes:
        if a.name.startswith('.')or a.domain!='FACE'or a.data_type not in ('INT','FLOAT','BOOLEAN'):continue
        arrkey=key+'_a%d'%len(fields)
        dtype={'INT':np.int32,'BOOLEAN':np.bool_,'FLOAT':np.float32}[a.data_type];z[arrkey]=arr(a.data,'value',dtype,1)[ix];fields[a.name]=arrkey
    q['objects'].append(dict(key=key,name=o.name,mesh=mesh.name,collections=[x.name for x in o.users_collection],layers=[k for k,oo in layers.items() if o.name in oo],
        props=props(o),mesh_props=props(mesh),materials=[x.name if x else ''for x in mesh.materials],vertices=len(V),faces=len(m),
        face_attributes=fields,hidden=o.hide_viewport,modifiers=[x.type for x in o.modifiers],
        bbox=[X.min(0).tolist(),X.max(0).tolist()]if len(V)else None))
np.savez(out/'new.npz',**z);(out/'new.npz').replace(out/'raw.npz')
(out/'new.json').write_text(json.dumps(q,ensure_ascii=False,allow_nan=False,indent=1,default=str))
(out/'new.json').replace(out/'raw.json')
print('SOURCE',s,sha,len(q['objects']),sum(o['faces']for o in q['objects']),q['unit'])
