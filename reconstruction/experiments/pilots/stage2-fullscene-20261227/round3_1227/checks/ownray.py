import bpy,hashlib,json,sys,numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
H=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest();L=lambda p:json.loads(p.read_text());s=bpy.context.scene;site=s['site'];X=Path(__file__).resolve().parents[1];root=X/'assess8'/sys.argv[sys.argv.index('--')+1];file=root/(site+'.json');plan=L(file);out=root/(site+'_hit.json');assert not out.exists() and H(file.with_suffix('.npz'))==plan['digest'];points=np.load(file.with_suffix('.npz'));model=H(bpy.data.filepath);assert model==L(X/'joined8'/site/'verified.json')['model'];layer=s.view_layers[0];bpy.context.window.view_layer=layer;layer.update();deps=bpy.context.evaluated_depsgraph_get();a=[];f=[];n=0;owners=[];ent={};rows=[];expected={r['entity']for r in plan['meta']};faces=0
for ob in layer.objects:
 if ob.type!='MESH'or ob.hide_render:continue
 assert not ob.hide_get(view_layer=layer);o=ob.evaluated_get(deps);m=o.data;M=np.array(o.matrix_world);co=np.empty(len(m.vertices)*3,'f4');m.vertices.foreach_get('co',co);v=co.reshape(-1,3)@M[:3,:3].T+M[:3,3];m.calc_loop_triangles();tri=np.empty(len(m.loop_triangles)*3,'i4');m.loop_triangles.foreach_get('vertices',tri);tri=tri.reshape(-1,3);f.append(tri+n);a.append(v);n+=len(v)
 if ob.name in expected:
  assert ob.name==ob['stable_id'] and len(tri)==len(m.polygons);ent[ob.name]=faces;g=np.empty(len(tri),'i4');m.attributes['region_id'].data.foreach_get('value',g);owners.append(g)
 else:owners.append(np.full(len(tri),-1,'i4'))
 faces+=len(tri)
assert set(ent)==expected;groups=np.concatenate(owners);bvh=BVHTree.FromPolygons(np.vstack(a).tolist(),np.vstack(f).tolist(),all_triangles=True);del a,f
for t in plan['meta']:
 match=set(int(x)+ent[t['entity']]for x in t['faces']);assert np.all(groups[list(match)]==t['group']);xyz=points[t['tag']];assert len(xyz)==t['tested'];hits=[]
 for cam in t['cam']:
  c=Vector(cam);ok=[]
  for p in xyz.tolist():
   v=Vector(p)-c;pt,_,i,length=bvh.ray_cast(c,v.normalized(),v.length+.05);ok.append(i in match and abs(length-v.length)<.01)
  hits.append(np.array(ok))
 count=int(np.sum(hits[0]&hits[1]));rows.append(dict(k=t['k'],j=t['j'],tested=len(xyz),common=count,each=[int(v.sum())for v in hits],total=t['total'],sufficient=count>=80 and count/t['total']>=.55,model=model,source=t['source'],angles=t['angles']))
out.write_text(json.dumps(dict(pairs=rows,model=model,shots=plan['photo'],queries=H(file),code=H(__file__)),ensure_ascii=False,allow_nan=False));print('HIT',site,len(rows),sum(r['common']for r in rows),flush=True)
