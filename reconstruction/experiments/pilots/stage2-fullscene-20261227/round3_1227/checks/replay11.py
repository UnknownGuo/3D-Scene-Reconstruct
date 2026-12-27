from core import *
from pathlib import Path
import numpy as np,sys,copy,hashlib,json
X=Path(__file__).resolve().parents[1];R=X/'review11';arms=['matched9','matched_replay9','native11'];runs=['pairmesh9','pair_again9','pairmesh11'];prods=['pairpack9','repack9','pack11'];stamp=lambda z:hashlib.sha256(json.dumps(z,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def same(a,b):
 assert a==b,[k for k in set(a)|set(b) if a.get(k)!=b.get(k)]
def check(s):
 d=X/'joined8'/s;a={};books=[];logs=[];gs=[];metas=[];raw=[];n=0
 for i,k in enumerate(arms):
  p=X/k/s;m=p/'model.blend';u=X/'attested/three11'/s/(k+'.json');w=load(u);f=p/'geometry.json';g=load(f);q=load(p/'delta.json');r=a[k]=dict(blend=sha(m),ledger=sha(p/'delta.json'),geometry=sha(f),witness=sha(u),assembler=q['scripts'],reader=sha(X/'join'/(runs[i]+'.py')));assert g['display']==w.pop('blend')==r['blend'] and g['src']==r['reader']and r['ledger']==w.pop('ledger');assert w['script']==sha(X/'checks/witness11.py');assert sha(p/'proxy.json')==sha(d/'proxy.json');assert all(sha(X/tag)==h for tag,h in q['scripts'].items());sp=w.pop('special');sel=g['selected'];assert len(w['layers'])==3 and set(g['receipts'])==set(sel);assert all(sha(p/'pair'/(ident+'.npz'))==row['hash']and row['valid'] for ident,row in g['receipts'].items());assert not g['bad'];r['special']=sp;books.append(w);logs.append(q);gs.append({t:v for t,v in g.items()if t not in ['display','src']});items={z['id']:z for z in q['lamp']['records'] if z['changed']};assert sp=={pref+ident:z['prior_error_deg']for ident,z in items.items()for pref in ('','EV_')}
  for scope in ('rt','welded/rt'):
   weld='/'in scope;b=p/scope;h=sha(b/'manifest.json');j=load(b/'manifest.json');opt=load(b.parent/'load_options.json');cold=R/'coldread'/s/scope/'rt_check.json' if i==1 else b.parent/'rt_check.json';assert h==opt['manifest_sha256']==load(cold)['file_sha256']['manifest.json'];assert j['face_hash']==sha(b/'faces.bin') and opt['scene_sha256']==sha(b/'scene.xml');assert j['aligned_from']==sha(d/scope/'manifest.json');y=d/'patches'/('uniform.json' if weld else 'plan.json');assert load(b.parent/'display.json')['sources']==[[str(y),sha(y)]];assert {z['id']for z in load(y)['assignments'] if z['material']!='concrete'}==set(j['split_entities']);true=sha(y);rt=load(cold);assert rt['all_positions_bitwise']and rt['all_indices_bitwise']and rt['status']=='pass';assert sha(d/scope/'manifest.json')==j['aligned_from']
   exp=dict(display=r['blend'],delta=r['ledger'],paired=r['geometry'],producer=sha(X/'join'/(prods[i]+'.py')),patch=true if i==2 else sha(d/'patches/plan.json'),proxy=sha(d/'proxy.json'),candidate=True,r3='native11: '+('welded reference' if weld else 'native split')+' / local lamp & crown corridor only' if i==2 else 'matched9: local exact lamps + canopy corridor; outside this corridor RT still uses simplifications');actual=j.pop('bundle');same(actual,exp);accepted=j.pop('acceptance');assert accepted==('HOLD: '+('welded reference' if weld else 'native split')+'; 152 local fixture and crown exchanges only; RF not accepted.' if i==2 else 'HOLD: matched lamp and canopy corridor only, original radio material splits.')
   for field in ['display','delta','paired','producer','patch','proxy']:
    changed=dict(actual);changed[field]='f'*64
    try:same(changed,exp)
    except AssertionError:n+=1
    else:raise AssertionError('incorrect provenance accepted')
   e=j['entities'];assert {u for u,z in e.items()if 'registered_source'in z.get('meta',{})}==set(sel)
   for ident in sel:assert e[ident]['meta'].pop('registered_source')==r['geometry'] and e[ident]['source_hash']==g['receipts'][ident]['hash']
   bodies={str(f0.relative_to(b)):sha(f0)for f0 in b.rglob('*')if f0.is_file()and f0.name!='manifest.json' and '__pycache__'not in f0.parts};assert len(bodies)>10;r[scope]=dict(manifest=h,checksum=sha(cold),bundle=actual,correct_patch=true,mismatch=actual['patch']!=true,acceptance=accepted,body=stamp(bodies),content=stamp(j),files=len(bodies));
   if i==0:raw.append(bodies);metas.append(j)
   else:same(bodies,raw[int(weld)]);same(j,metas[int(weld)])
  if i:same(books[0],w);same(gs[0],gs[i]);
 same(logs[0],logs[1]);a0=logs[0];a1=logs[2];p0=a0['lamp']['records'];p1=a1['lamp']['records'];assert len(p0)==len(p1);different=[];prior=[];tt=[];oo=[]
 for u,v in zip(p0,p1):
  if u['id']!=v['id']or u['reason']!=v['reason']or u['changed']!=v['changed']:different.append(u['id'])
  tt.append(abs(u['yaw_delta_deg']-v['yaw_delta_deg']));oo.append(abs(u['offset_m']-v['offset_m']))
  if u.get('prior_error_deg')!=v.get('prior_error_deg'):
   assert u['prior']['strong']and abs(u['prior_error_deg']-v['prior_error_deg'])<1.e-10;prior.append([u['id'],u['prior_error_deg'],v['prior_error_deg']]);v['prior_error_deg']=u['prior_error_deg']
 a1.pop('scripts');a0.pop('scripts');same(a1,a0);assert not different and n==36;result=dict(site=s,links=a,source=sha(__file__),layers=books[0]['layer_hashes'],checked_layers=3,objects=w['objects'],paired=len(sel),n=len(p1),files=sum(len(x) for x in raw),tamper=n,routing_changes=different,prior_delta=prior,max_turn=max(tt,default=0),max_offset=max(oo,default=0),scope='Three reopened displays. Prior angle metadata and ledger links audited separately. Full native RT tree except Python bytecode; manifests resolved field by field. No new RF trial.');save(R/(s+'-replay.json'),result);print('EQUIVALENT',s,w['objects'],result['files'],len(prior),flush=True)
for s in sites:check(s)
