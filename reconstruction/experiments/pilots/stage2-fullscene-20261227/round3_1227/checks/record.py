import bpy,hashlib,json,sys,numpy as np
from pathlib import Path
X=Path(__file__).resolve().parents[1];root=X/sys.argv[sys.argv.index('--')+1];s=bpy.context.scene;site=s['site'];mode=sys.argv[sys.argv.index('--')+2];v=bpy.context.view_layer;v.update();obs=[o for o in v.objects if o.type=='MESH'];keys=[o['stable_id'] for o in obs];assert len(set(keys))==len(keys);h=lambda x:hashlib.sha256(x).hexdigest();cal={};cache={};
for ob in obs:
 m=ob.data;key=ob['stable_id'];idx=m.as_pointer()
 if idx not in cache:
  a=hashlib.sha256()
  for coll,attr,n,dtype in [(m.vertices,'co',3,'f'),(m.loops,'vertex_index',1,'i'),(m.polygons,'loop_start',1,'i'),(m.polygons,'loop_total',1,'i'),(m.polygons,'material_index',1,'i')]+[(m.attributes[t].data,'value',1,'i')for t in ('source_code','radio_class','surface_role','region_id') if t in m.attributes]:
   arr=np.empty(len(coll)*n,dtype=dtype);coll.foreach_get(attr,arr);a.update(arr.tobytes())
  for layer in m.uv_layers:
   uv=np.empty(2*len(layer.uv),'f4');layer.uv.foreach_get('vector',uv);a.update(uv.tobytes())
  cache[idx]=a.hexdigest()
 materials=[]
 for q in ob.material_slots:
  mat=q.material
  if mat is None:materials.append(None);continue
  images=[h(node.image.packed_file.data) for node in mat.node_tree.nodes if node.type=='TEX_IMAGE'and node.image and node.image.packed_file]if mat.node_tree else []
  materials.append((mat.name,list(mat.diffuse_color),mat.get('radio_material'),mat.get('evidence_code'),images))
 tag=ob.get('geom_source');cal[key]=[cache[idx],np.array(ob.matrix_world).ravel().tolist(),materials,tag,ob.get('evidence_key')]
dir=root/site;dir.mkdir(parents=True,exist_ok=True);path=dir/(mode+'.json');assert not path.exists();path.write_text(json.dumps(cal,ensure_ascii=False,sort_keys=True));print('STATIC',site,len(cal),h(path.read_bytes()),flush=True)
