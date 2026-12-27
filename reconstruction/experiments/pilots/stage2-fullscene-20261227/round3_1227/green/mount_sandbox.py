"""Explicitly isolated: requires a fresh, unsaved Blender, never an open D5 site."""
import bpy,numpy as np,hashlib,json
from pathlib import Path
G=Path(__file__).resolve().parent; folder=G/'sandbox';folder.mkdir(exist_ok=True)
assert not bpy.data.filepath and not bpy.context.scene.get('site')
bpy.ops.wm.read_factory_settings(use_empty=True);scene=bpy.context.scene;scene['site']='sandbox';scene['test_only']=True;scene.unit_settings.system='METRIC'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();result=dict(site='sandbox',live_added=0,mounted={})
def mount(kind,x):
 p=G/'clean'/(kind+'.npz');j=json.loads(p.with_suffix('.json').read_text());lock=Path(j['source_lock']);assert sha(lock)==j['source_lock_sha256']
 assert j['kind']==kind and j['license']=='CC0-1.0' and sha(p)==j['sha256'] and j['topology']==dict(valid=True,closed=True,intersect=False)
 assert j['units']=='m' and j['origin']=='bottom center' and j['up']=='+Z'
 with np.load(p) as z:v=z['v'];f=z['f']
 assert abs(v[:,2].min())<1e-6 and abs((v.max(0)+v.min(0))[:2]).max()<1e-5
 mesh=bpy.data.meshes.new(j['id']);mesh.from_pydata(v.tolist(),[],f.tolist());mesh.update()
 mat=bpy.data.materials.new(j['material']);mat.diffuse_color=(.42,.03,.02,1.) if kind=='fire_hydrant' else (.08,.09,.09,1.) if j['material']=='metal' else (.30,.15,.06,1.)
 mat.metallic=.8 if j['material']=='metal' else 0.;mat.roughness=.55;mat['physical_material']=j['material'];mesh.materials.append(mat)
 obj=bpy.data.objects.new('SANDBOX_'+kind,mesh);scene.collection.objects.link(obj);obj.location.x=x;obj['kind']=kind;obj['geom_source']='inferred';obj['source_asset_url']=j['link'];obj['sha']=sha(p);obj['license']=j['license'];obj['test_only']=True
 return x+float(np.ptp(v[:,0]))*.5
last=0.
for k in ['fire_hydrant','gate','picnic_table','bench']:
 j=json.loads((G/'clean'/(k+'.json')).read_text());last=mount(k,last+1.+j['dimensions'][0]*.5)
p=folder/'test_only.blend';bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(p),compress=True)
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene;assert s['site']=='sandbox' and len(s.objects)==4
for o in s.objects:
 k=o['kind'];a=G/'clean'/(k+'.npz');z=np.load(a);j=json.loads(a.with_suffix('.json').read_text());assert o['sha']==sha(a) and o['license']=='CC0-1.0' and o.active_material['physical_material']==j['material'] and o['test_only']
 v=np.empty(3*len(o.data.vertices),'f4');o.data.vertices.foreach_get('co',v);v=v.reshape(-1,3);f=np.empty(len(o.data.loops),'i4');o.data.loops.foreach_get('vertex_index',f);assert np.array_equal(f.reshape(-1,3),z['f']) and np.array_equal(v,z['v']) and np.allclose(o.scale,[1,1,1]);T=np.array(o.matrix_world);w=v@T[:3,:3].T+T[:3,3]
 result['mounted'][k]=dict(id=j['id'],source=o['geom_source'],mesh=str(a.relative_to(G)),metadata=str(a.with_suffix('.json').relative_to(G)),reopened=True,min_z_m=float(w[:,2].min()),uniform_scale=float(o.scale[0]),faces=len(f)//3,material=j['material'],source_lock=j['source_lock_sha256'])
result['blend_sha256']=sha(p);(folder/'receipt.json').write_text(json.dumps(result,indent=1));print('SANDBOX',len(s.objects),result['blend_sha256'])
