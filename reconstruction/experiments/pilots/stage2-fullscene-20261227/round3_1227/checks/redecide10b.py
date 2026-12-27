from pathlib import Path
import bpy,numpy as np,runpy,sys,hashlib,json,copy
X=Path(__file__).resolve().parents[1];R=X/'review10';s=bpy.context.scene;site=s['site'];D=X/'matched9'/site;L=lambda p:json.loads(p.read_text());h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();a,b=sys.argv[sys.argv.index('--')+1:][:2];code=X/'join'/a;l=runpy.run_path(str(code));v=s.view_layers[0];bpy.context.window.view_layer=v
for vl in s.view_layers:vl.update()
ref=L(D/'delta.json');q=[t for t in ref['lamp']['records']if t['prior']['strong']and t['changed']]
if b=='reverse':
 assert q;x=q[0];z=next(i for i in L(Path('seat_v5',site,'patch.json'))['extras']if i['id']==x['id']);e=copy.deepcopy(z);world=l['World'](site);o=s.objects[x['id']];
 for m in e['evidence']['supports']:m['top_shift']*=-1
 u=l['plan'](world,e,o)[0];print('PERTURB',site,x['id'],u['reason'],u['prior_error_deg'],flush=True);assert u['prior']['strong'] and u['reason']=='multi_view_conflict','wrong directional veto after reversing fitted prior'
 (R/'perturb.json').write_text(json.dumps(dict(site=site,id=x['id'],original=x['prior_error_deg'],reversed=u['reason'],angle=u['prior_error_deg'],code=h(code))))
else:
 assert h(Path(bpy.data.filepath))==h(X/'shore7'/site/'model.blend')
 for k in ['arch','green']:
  runpy.run_path(str(X/k/'apply.py'))['apply'](site)
  for vl in s.view_layers:vl.update()
 p=l['apply'](site);refrow={t['id']:t for t in ref['lamp']['records']};out=[];assert {r['id']for r in p['records']}==set(refrow)
 for x in p['records']:
  y=refrow[x['id']];assert x['classification']==y['classification']and x['prior']==y['prior'];same=x['changed']==y['changed']and x['reason']==y['reason'];e=None
  if x['changed']and y['changed']:
   o=s.objects[x['id']];w=l['local_vertices'](o.data).astype('f8')+np.array(o.matrix_basis)[:3,3];r=np.load(D/'pair'/(x['id']+'.npz'))['v'];e=float(np.abs(w-r).max());same=bool(same and e<.0001 and [r['clear']for r in y['rays']]==[r['clear']for r in x['rays']])
  out.append(dict(id=x['id'],same=same,changed=x['changed'],strong=x['prior']['strong'],err=e,before=y.get('prior_error_deg'),after=x.get('prior_error_deg'),reason=x['reason']))
 (R/(site+'.veto.json')).write_text(json.dumps(dict(code=h(code),ref=h(D/'delta.json'),items=out)));print('REDECIDE',site,len(out),sum(not r['same']for r in out),flush=True)
