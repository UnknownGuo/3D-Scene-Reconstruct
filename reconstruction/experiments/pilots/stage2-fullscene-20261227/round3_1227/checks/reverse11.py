import bpy,hashlib,runpy,sys,numpy as np,json
from pathlib import Path
X=Path(__file__).resolve().parents[1];R=X/'review11';sc=bpy.context.scene;site=sc['site'];src=Path(bpy.data.filepath);load=lambda p:json.loads(p.read_text());h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();d=X/'built11'/site;ref=load(d/'delta.json');mod=X/'join/roads10.py';assert h(mod)==ref['scripts']['join/roads10.py'];assert h(src)==h(X/'shore7'/site/'model.blend');bpy.context.window.view_layer=sc.view_layers[0];l=runpy.run_path(str(mod));expected={t['id']:t for t in ref['lamp']['records']};q={k for k,t in expected.items()if t['prior']['strong']and t['changed']};assert q
for layer in sc.view_layers:layer.update()
for k in ['arch','green']:
 runpy.run_path(str(X/k/'apply.py'))['apply'](site)
 for layer in sc.view_layers:layer.update()
# Perturb a private copy of the actual roster only. No patching of planning functions.
M=R/'reverse_input'/site;M.mkdir(parents=True,exist_ok=False);orig=Path('seat_v5')/site/'patch.json';path=M/'seat_v5'/site/'patch.json';path.parent.mkdir(parents=True);base=load(orig);start={};ns=l['apply'].__globals__;actual=ns['ROOT'];(M/'ground_d').symlink_to(actual/'ground_d',target_is_directory=True)
for x in base['extras']:
 k=x['id']
 if k not in q:continue
 start[k]=l['local_vertices'](sc.objects[k].data).copy()
 for z in x['evidence']['supports']:z['top_shift']*=-1
path.write_text(json.dumps(base,ensure_ascii=False,allow_nan=False));ns['ROOT']=M
try:run=l['apply'](site)
finally:ns['ROOT']=actual
assert set(start)==q;decisions={};diff=[]
for t in run['records']:
 k=t['id'];u=expected[k]
 if k in q:
  o=sc.objects[k];decisions[k]=dict(strong=t['prior']['strong'],reason=t['reason'],changed=t['changed'],unmodified=bool(np.array_equal(l['local_vertices'](o.data),start[k])and 'r3_lamp'not in o and 'r3_lamp'not in sc.objects['EV_'+k]),angle=t['prior_error_deg'],before=u['prior_error_deg']);continue
 if t!=u:diff.append(k)
assert len(run['records'])==len(expected);result=dict(init=h(src),test=h(Path(__file__)),module=h(mod),model=h(d/'model.blend'),control=h(d/'delta.json'),roster=h(orig),perturb=h(path),decisions=decisions,else_different=diff,total=len(expected))
with (R/(site+'-flipped.json')).open('x')as f:json.dump(result,f,indent=1)
print('VETO11',site,[(k,v['reason'],v['angle'])for k,v in decisions.items()],diff)
