import bpy,sys,json,numpy as np,hashlib,os
from pathlib import Path
X=Path(__file__).resolve().parents[1];s=bpy.context.scene;site=s['site'];d=X/'edit8b'/site;op=sys.argv[sys.argv.index('--')+1];source=Path(bpy.data.filepath);d.mkdir(parents=True,exist_ok=True)
def scan():
 obs={};vls={}
 for i,vl in enumerate(s.view_layers):
  bpy.context.window.view_layer=vl;bpy.context.view_layer.update();vls[i]=set()
  for x in vl.objects:
   if x.type!='MESH':continue
   z=x.get('stable_id');assert z and z not in vls[i];vls[i].add(z);assert x.get('source_role')==(3 if i==2 else (i+1 if x.get('kind')=='vehicle' else 0)),(x.name,x.get('source_role'));entry=[x.name,x.data.name,x.matrix_world.copy().translation[:],x.get('geom_source'),x.get('version'),len(x.data.polygons),len(x.data.vertices),[m.material.name for m in x.material_slots if m.material]];obs[str(i)+'_'+z]=entry
 assert vls[0]==vls[1]==vls[2];assert len(s.view_layers)==3
 for k in vls[0]:
  base=obs['0_'+k];edit=obs['1_'+k];veh=s.objects[base[0]]['kind']=='vehicle';assert edit[0]==('ED_'+k if veh else base[0]) and edit[1:]==base[1:],k;assert obs['2_'+k][1]==base[1] and obs['2_'+k][2]==base[2],k
 bpy.context.window.view_layer=s.view_layers[0];bpy.context.view_layer.update();return obs
old=d/'input.json';back=d/'moved.blend';step=(1.,0.,0.)
if op=='move':
 assert not back.exists() and not old.exists();a=scan();keys=['Terrain'];cohort=[]
 for label,fn in [('crown',lambda o:o.get('r3_green')),('lamp',lambda o:o.get('r3_lamp')),('building',lambda o:o.get('kind')=='building' and not o.children and o.parent is None),('glass',lambda o:o.name.startswith('R3_')and o.get('kind')=='glass_panel'),('water',lambda o:o.get('kind')=='water_patch')]:
  opts=sorted(o['stable_id'] for o in s.view_layers[0].objects if o.type=='MESH' and fn(o))
  if opts:keys.append(opts[0]);cohort.append(label)
 attached={k:[v['stable_id']for v in s.objects[a['0_'+k][0]].children_recursive if v.type=='MESH'] for k in keys}
 for k,children in attached.items():assert not set(children)&set(keys) and set(children)=={v['stable_id']for v in s.objects[a['2_'+k][0]].children_recursive if v.type=='MESH'}
 for k in keys:
  for i in ('0','2'):
   o=s.objects[a[i+'_'+k][0]];o.location.x+=1.
 predicted=scan();old.write_text(json.dumps(dict(ids=keys,attached=attached,objects=a,cohort=cohort,source=hashlib.sha256(source.read_bytes()).hexdigest(),predicted=predicted)))
 bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(back),compress=True)
elif op=='verify':
 assert source==back;info=json.loads(old.read_text());a=info['objects'];b=json.loads(json.dumps(scan()));assert set(a)==set(b)
 for k,v in a.items():
  assert b[k]==info['predicted'][k],(k,'state changed after reopening')
  if k[2:]in set(info['ids']).union(*info['attached'].values()):
   step=np.array(b[k][2])-v[2];assert np.allclose(step,[1,0,0],rtol=0,atol=1.e-4),(k,step);v[2]=b[k][2]
  assert v==b[k],k
 (d/'verified.json').write_text(json.dumps(dict(site=site,source=info['source'],samples=info['ids'],attached=info['attached'],cohort=info['cohort'],objects=len(a)//3,moved_copy=hashlib.sha256(back.read_bytes()).hexdigest())))
 print('READBACK',site,len(a)//3,info['ids'],flush=True)
else:raise ValueError(op)