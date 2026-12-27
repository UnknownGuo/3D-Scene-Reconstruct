import bpy,sys,json,numpy as np,hashlib
from pathlib import Path
X=Path(__file__).resolve().parents[1];D=X/'review11';H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();sc=bpy.context.scene;s=sc['site'];k=sys.argv[sys.argv.index('--')+1];src=Path(bpy.data.filepath);mp=src.parent/'rt/manifest.json';geo=src.parent/'geometry.json';load=lambda p:json.loads(p.read_text());keys={i for i,a in load(geo)['selected'].items() if a=='canopy'};assert keys;pack={};vl=sc.view_layers[0];vl.update();st={n:rec['meta']['parent']for n,rec in load(mp)['entities'].items()if rec['kind']=='trunk'and rec['meta']['parent']in keys};out=X/'stemstudy12/display';out.mkdir(exist_ok=True);dest=out/(s+'.npz');assert not dest.exists()
for key in st:
 o=vl.objects[key];assert o['kind']=='trunk';m=o.data;M=np.array(o.matrix_world);v=np.empty((len(m.vertices),3),'f4');m.vertices.foreach_get('co',v.ravel());v=(v@M[:3,:3].T+M[:3,3]).astype('f4');m.calc_loop_triangles();f=np.empty(3*len(m.loop_triangles),'i4');m.loop_triangles.foreach_get('vertices',f);pack['v'+key]=v;pack['f'+key]=f.reshape(-1,3)
np.savez_compressed(dest,model=H(src),code=H(Path(__file__)),manifest=H(mp),plan=H(geo),**pack);print('COLD',s,len(st))
