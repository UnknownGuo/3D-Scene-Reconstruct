import bpy,sys,json,numpy as np,hashlib
from pathlib import Path
X=Path(__file__).resolve().parents[1];D=X/'review11';H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();sc=bpy.context.scene;s=sc['site'];k=sys.argv[sys.argv.index('--')+1];src=Path(bpy.data.filepath);ref=D/(s+'-physical.json');items=json.loads(ref.read_text())['scope']['rt']['clashes'];keys=sorted(set(o for pair in items for o in pair));assert keys;pack={};vl=sc.view_layers[0];vl.update()
for key in keys:
 o=vl.objects[key];assert o['kind']=='canopy';m=o.data;M=np.array(o.matrix_world);v=np.empty((len(m.vertices),3),'f4');m.vertices.foreach_get('co',v.ravel());v=(v@M[:3,:3].T+M[:3,3]).astype('f4');m.calc_loop_triangles();f=np.empty(3*len(m.loop_triangles),'i4');m.loop_triangles.foreach_get('vertices',f);pack[key]=v[f.reshape(-1,3)]
np.savez_compressed(D/(k+'.npz'),source=H(src),code=H(Path(__file__)),sheet=H(ref),**pack);print('CROWNSET',k,s,len(pack))
