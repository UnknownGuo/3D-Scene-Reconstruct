import sys,bpy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from common import *
for s in SITES:
 f=base(s)/('t11_'+s+'_coarse.blend');digest=sha(f)
 bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.wm.open_mainfile(filepath=str(f),load_ui=False)
 rows=[]
 for ob in bpy.context.scene.objects:
  if ob.type!='MESH':continue
  v=np.empty(len(ob.data.vertices)*3,'f');ob.data.vertices.foreach_get('co',v)
  rows.append(dict(key=ob.name,cls=ob.get('cls'),properties=list(ob.keys()),dims=list(ob.dimensions),finite=np.isfinite(v).all(),faces=len(ob.data.polygons)))
 check(sha(f)==digest,'file changed')
 a=dict(bytes=f.stat().st_size,digest=digest,scene_attrs=list(bpy.context.scene.keys()),count=len(rows),nonfinite=sum(not r['finite'] for r in rows),peak=max(q['faces'] for q in rows),over_budget=sum(q['faces']>20000 for q in rows),faces=sum(q['faces'] for q in rows))
 print('V4',s,a,flush=True);save(work(s)/'v4_mesh.json',dict(a,objects=rows))
