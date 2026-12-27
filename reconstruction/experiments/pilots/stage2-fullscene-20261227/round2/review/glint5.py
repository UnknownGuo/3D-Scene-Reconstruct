"""Default layer geometry only. Every clipped RGB pixel reprojected at its centre."""
import bpy,numpy as np,sys,json,hashlib,collections
from pathlib import Path
from mathutils.bvhtree import BVHTree
from mathutils import Vector
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
t=next(x for x in load('private/clean5/registry.json') if x['key']=='clerestory');image=Path('private/clean5/after/clerestory.png');a=load(image.with_suffix('.json'));assert a['model_sha']==sha(bpy.data.filepath) and a['pose_hash']==t['pose_hash'] and a['sha256']==sha(image)
s=bpy.context.scene;bpy.context.window.view_layer=s.view_layers[0];bpy.context.view_layer.update();graph=bpy.context.evaluated_depsgraph_get();parts=[];md=load(Path(bpy.data.filepath).parent/'rt/manifest.json');C=Vector(t['C']);M=np.asarray(t['R']).T@np.linalg.inv(t['K']);
for ob in bpy.context.view_layer.objects:
 if ob.type!='MESH' or ob.hide_render:continue
 o=ob.evaluated_get(graph);m=o.data;vs=np.empty(len(m.vertices)*3,'f');m.vertices.foreach_get('co',vs);v=vs.reshape(-1,3);T=np.asarray(o.matrix_world);verts=v@T[:3,:3].T+T[:3,3];fs=np.empty(len(m.loops),'i');m.loops.foreach_get('vertex_index',fs);assert len(fs)==len(m.polygons)*3;parts.append((BVHTree.FromPolygons(verts.tolist(),fs.reshape(-1,3).tolist(),all_triangles=True),o))
px=np.load('audit/glint5-pixels.npy');hits=collections.Counter();miss=0;faces=set()
for y,x in px:
 d=Vector(M@[x+.5,y+.5,1.]).normalized();hit=None;z=3000.
 for tree,o in parts:
  loc,n,f,dist=tree.ray_cast(C,d,z)
  if loc is not None and dist<z:z=dist;hit=(o,f)
 if hit is None:miss+=1;continue
 o,i=hit;id=o['stable_id'];name=md['material_names'][o.data.attributes['radio_class'].data[i].value];hits[id+'/'+name]+=1;faces.add((id,i))
result=dict(scope='First opaque geometry intersection at pixel centre, not a judgement on subpixel coverage, reflections or glass transmittance',blend=sha(bpy.data.filepath),image=sha(image),rays=len(px),miss=miss,hits=hits,unique_faces=len(faces),script=sha(__file__),pose=t['pose_hash']);print('FIRST',hits,miss);Path('audit/glint5.json').write_text(json.dumps(result,indent=2))
