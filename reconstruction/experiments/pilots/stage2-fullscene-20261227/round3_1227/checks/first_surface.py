"""Paired first geometry (not material opacity) for the original camera incl. all evaluated visible-layer meshes."""
from pathlib import Path
import bpy,sys,numpy as np,json,hashlib
from mathutils import Vector
from mathutils.bvhtree import BVHTree
H=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
which,root=sys.argv[sys.argv.index('--')+1:][:2];root=Path(root);out=root/'line';out.mkdir(exist_ok=True);scene=bpy.context.scene;vl=scene.view_layers[0];bpy.context.window.view_layer=vl;vl.update();g=bpy.context.evaluated_depsgraph_get();site=scene['site'];rows=[t for t in json.loads((root/'registry.json').read_text()) if t['site']==site];assert rows
vs=[];fs=[];ids=[];n=0;terrains=0;included=0
for ob in vl.objects:
 if ob.type!='MESH' or ob.hide_render:continue
 assert not ob.hide_get(view_layer=vl),ob.name
 o=ob.evaluated_get(g);me=o.data;world=np.array(o.matrix_world);island=o.get('stable_id')=='Terrain';terrains+=int(island)
 co=np.empty(3*len(me.vertices),'f4');me.vertices.foreach_get('co',co);v=co.reshape(-1,3)@world[:3,:3].T+world[:3,3];me.calc_loop_triangles();tri=np.empty(len(me.loop_triangles)*3,'i4');me.loop_triangles.foreach_get('vertices',tri);f=tri.reshape(-1,3)
 if island:
  assert len(f)==len(me.polygons);F=f.copy();V=v.astype('f4');m=np.zeros(len(f),'i4');me.attributes['radio_class'].data.foreach_get('value',m)
 if not len(f):continue
 vs.append(v);fs.append(f+n);ids.append(np.arange(len(f),dtype='i4')if island else np.full(len(f),-2,'i4'));n+=len(v);included+=1
assert terrains==1;idx=np.concatenate(ids);bvh=BVHTree.FromPolygons(np.vstack(vs).tolist(),np.vstack(fs).tolist(),all_triangles=True);digest=H(bpy.data.filepath);print('BVH',site,included,len(idx),flush=True)
for t in rows:
 k=t['key'];file=out/(k+'_'+which+'.npz');assert not file.exists();C=np.array(t['C']);K=np.array(t['K']);R=np.array(t['R']);W,Ht=t['size'];M=R.T@np.linalg.inv(K);origin=Vector(C);hit=np.full((Ht,W),-1,dtype='i4');row=np.stack([np.arange(W)+.5,np.ones(W),np.ones(W)],axis=1)
 for y in range(Ht):
  row[:,1]=y+.5;directions=row@M.T
  for x,direct in enumerate(directions.tolist()):
   j=bvh.ray_cast(origin,Vector(direct).normalized(),3000.)[2]
   if j is not None:hit[y,x]=idx[j]
 np.savez_compressed(file,hit=hit,model=digest,pose=t['pose_hash'],included=included,triangles=len(idx),material=hashlib.sha256(m.tobytes()).hexdigest(),faces=hashlib.sha256(F.tobytes()).hexdigest(),xyz=hashlib.sha256(V.tobytes()).hexdigest());print(k,which,int(np.sum(hit>=0)),flush=True)
