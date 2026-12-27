"""Run against actual in-memory Blender D5; no file saving by the implementation."""
import bpy,json,runpy,sys,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
s=bpy.context.scene;site=s['site'];root=Path('assembled_d5')/site;d=json.loads((root/'trees.json').read_text());f={k for k,v in d['objects'].items() if v['status']=='fallback'}
def state():
 return {o.name:(o.data.as_pointer() if o.data else None, tuple(x for row in o.matrix_world for x in row), tuple(slot.material.name if slot.material else None for slot in o.material_slots)) for o in s.objects}
# D5 stores unloaded matrices on excluded layers until first depsgraph evaluation.
for view in s.view_layers:view.update()
before=state();fn=P/'apply.py'; res=runpy.run_path(str(fn))['apply'](site) if fn.is_file() else {}
for view in s.view_layers:view.update()
after=state(); changed={k for k in f if s.objects[k].get('display_template')}
print(site,len(f),len(changed),flush=True)
assert not f or changed,'D5 fallback set unchanged: expected measurable natural crown gain'
assert before.keys()==after.keys() and len(d['objects'])==res['total'] and len(changed)==res['added']
unexpected={k for k in before if before[k]!=after[k]} - {k for key in changed for obj in (s.objects[key],s.objects['EV_'+key]) for k in [obj.name,*[x.name for x in obj.children]]}
if unexpected:print('CHANGES',len(unexpected),[(k,before[k],after[k]) for k in sorted(unexpected)[:2]])
assert {k for k in before if before[k]!=after[k]} <= {k for key in changed for obj in (s.objects[key],s.objects['EV_'+key]) for k in [obj.name,*[x.name for x in obj.children]]}
assert set(res['decisions'])==f and res['remaining']==len(f)-len(changed)
for k in changed:
 a=s.objects[k];b=s.objects['EV_'+k];assert a.data==b.data and np.max(np.abs(np.array(a.matrix_world)-np.array(b.matrix_world)))<.0008
 assert a.get('display_geometry_source')=='inferred' and a.get('lower_clearance_m')>=2
 z=np.load(Path('trees/ready')/(a['display_template']+'.crown.npz') if (Path('trees/ready')/(a['display_template']+'.crown.npz')).exists() else P/'ready'/(a['display_template']+'.crown.npz'))
 v=np.empty(len(a.data.vertices)*3,'f4');a.data.vertices.foreach_get('co',v);assert np.array_equal(v.reshape(-1,3),z['v'])
 f0=np.empty(len(a.data.loops),'i4');a.data.loops.foreach_get('vertex_index',f0);assert np.array_equal(f0.reshape(-1,3),z['f'])
 t=np.array(a.matrix_world);xyz=v.reshape(-1,3)@t[:3,:3].T+t[:3,3];r=res['decisions'][k];size=np.ptp(xyz,0);old=np.array(r['original_box']); ratio=size/np.ptp(old,0)
 assert np.all(xyz>=old[0]-.0008) and np.all(xyz<=old[1]+.0008) and np.all(ratio>=[.63,.63,.65])
 assert max(a.scale)/min(a.scale)<=2.65 and xyz[:,2].min()-r['terrain_upper_bound_m']>=2
 assert all(slot.material.name=='来源 1 · inferred' for slot in b.material_slots)
path=P/(sys.argv[-1] if sys.argv[-2]=='--' else 'out');path.mkdir(exist_ok=True);(path/(site+'.json')).write_text(json.dumps(res,indent=1,allow_nan=False))
print('PASS LIVE',site,res['added'],res['remaining'],flush=True)
