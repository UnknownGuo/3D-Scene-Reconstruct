from core import *
from pathlib import Path
import sys,shutil
X=Path(__file__).resolve().parents[1];sys.path.insert(0,str(X/'join'));from materialize import build
D=X/'archlab'/sys.argv[1];votes=load(D/'votes.json');keys={t['site']for t in votes.values()if t['use']}
for s in sorted(keys):
 a=X/'joined8'/s;r=X/'matched9'/s;d=D/s;plan=load(a/'patches/plan.json');reopened=load(d/'reopen.json');assert reopened['votes']==sha(D/'votes.json');P=d/'patches';P.mkdir(exist_ok=False);entries={t['id']:t for t in votes.values() if t['use']and t['site']==s};assert set(entries)==set(reopened['changed']);extra=[];covered=set()
 for z in plan['assignments']:
  k=z['id']
  if k not in entries:continue
  t=entries[k];assert k not in covered and z['material']=='concrete' and set(t['faces'])<set(z['faces']);covered.add(k);z['faces']=sorted(set(z['faces'])-set(t['faces']));extra.append(dict(id=k,faces=t['faces'],material=t['material'],evidence=dict(t,receipt=sha(D/'votes.json'))))
 assert covered==set(entries);plan['assignments']+=extra;pairs=load(r/'geometry.json');handled=set()
 for item in plan['extras']:
  k=item['id']
  if k in pairs['selected']:
   p=P/(k+'.npz');shutil.copyfile(r/'pair'/p.name,p);item.update(rt_mesh=p.name,rt_mesh_sha=sha(p));handled.add(k)
 assert set(pairs['selected'])==handled;patch=P/'plan.json';save(patch,plan);build(a/'carrier/rt',d/'rt',[patch]);m=load(d/'rt/manifest.json');m.update(bundle=dict(display=sha(d/'model.blend'),approval=sha(D/'votes.json'),patch=sha(patch),parent=sha(r/'rt/manifest.json')),acceptance='HOLD: three inferred roof patches, no UTD approval');save(d/'rt/manifest.json',m);opts=load(d/'load_options.json');opts.update(manifest_sha256=sha(d/'rt/manifest.json'));save(d/'load_options.json',opts)
