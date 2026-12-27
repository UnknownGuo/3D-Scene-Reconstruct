from core import *
from pathlib import Path
import copy,json,hashlib,sys
X=Path(__file__).resolve().parents[1];R=X/'review10'/'resolved';R.mkdir(exist_ok=False);P=X/'joined8';forms=['matched9','matched_replay9'];prod=['pairpack9','repack9']
def clean(s,k,m,system):
 d=X/forms[system]/s;g=d/'geometry.json';b=m['bundle'];q=load(g);assert b['display']==q['display']==sha(d/'model.blend')and b['producer']==sha(X/'join'/(prod[system]+'.py')) and b['paired']==sha(g);assert b['delta']==sha(d/'delta.json')and b['proxy']==sha(P/s/'proxy.json');assert m['aligned_from']==sha(P/s/k/'manifest.json');assert b['patch']==sha(P/s/'patches/plan.json');sel=set(q['selected']);a=copy.deepcopy(m);e=a['entities'];assert len(sel)==len([x for x in e.values()if 'registered_source'in x.get('meta',{})])
 for t in sel:
  assert e[t]['meta']['registered_source']==b['paired'];e[t]['meta']['registered_source']='@paired'
 for link in ('display','producer','paired'):a['bundle'][link]='@'+link
 return a,sel
for s in sites:
 for k in ('rt','welded/rt'):
  pair=[X/root/s/k/'manifest.json'for root in forms];m,n=map(load,pair);(l,sel),(r,sel2)=[clean(s,k,q,i)for i,q in enumerate((m,n))];assert sel==sel2 and l==r;alter=copy.deepcopy(n);alter['objects'][0]['material']='invalid';assert clean(s,k,alter,1)[0]!=l;patch=P/s/'patches'/('uniform.json'if '/' in k else 'plan.json');assign=load(patch)['assignments'];assert {u['id']for u in assign if u['material']!='concrete'}==set(m['split_entities']);bb=dict(m['bundle'],patch=sha(patch));ident=s+('-welded' if '/'in k else '-split');save(R/(ident+'.json'),dict(status='HOLD',site=s,scope=k,original=m['bundle'],bundle=bb,correction=bb!=m['bundle'],corrected_source=str(patch.relative_to(X)),aligned=len(sel),manifests=list(map(sha,pair)),tamper_rejected=True,mismatch=[],comparison=sha(__file__),reason='Read-only overlay. Every producer, display and geometry reference resolved first. Manifest itself is retained byte-exact for RF station linkage. All non-provenance keys compared.',normalized=hashlib.sha256(json.dumps(l,sort_keys=True).encode()).hexdigest()));print(ident,len(sel),bb!=m['bundle'])
