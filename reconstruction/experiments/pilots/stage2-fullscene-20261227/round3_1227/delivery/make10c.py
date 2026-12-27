from pathlib import Path
import json,sys,hashlib
from collections import Counter
X=Path(__file__).resolve().parents[1];D=X/'delivery';k=sys.argv[1];h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();L=lambda p:json.loads(p.read_text());q=L(D/(k+'.payload'));P=X/'assess8/locator.json';seen=L(P);assert set(seen)==set(t['k']for t in q['cases']);q['checks']['assess8/locator.json']=h(P)
for t in q['cases']:
 hits=seen[t['k']];assert all(t['pose']==hits[g]['pose']for g in ['D5','R3']);t['first']=hits
show=Counter(t['first']['R3']['target_count']>0 for t in q['cases']);q['visible']=show[True];q['miss']=show[False];print('LOCATED',show)
import io,base64
from PIL import Image
A=X/'review10';P=X/'private';S=X/'matched9';q['lane']={};q['veto']=L(A/'route.json');q['totalMapped']=0;q['h27']=L(A/'h27.json');q['photoReview']={};q['attempts']=[dict(site=z['request']['site'],id=z['request']['id'],answer=z['answer'])for z in L(P/'initial/bound_gpt-6.2-sol.json')]
def link(*paths):
 for f in paths:
  name=str(f.relative_to(X));hs=h(f);assert name not in q['checks'] or q['checks'][name]==hs;q['checks'][name]=hs
link(A/'paired_readings.json',A/'route.json',A/'h27.json',X/'join/roads10.py',X/'land/grade10.py',X/'checks/independent10.py',X/'checks/map10.py',X/'checks/test_grade10.py',X/'checks/h27_10.py',P/'initial/bound_gpt-6.2-sol.json',P/'initial/complement/morphology.json',P/'initial/complement/records.json',P/'initial/survey/records.json',X/'vision/water.json',X/'checks/test_dry.py',X/'checks/gradTaper10.py',X/'land/bindSlope10.py',X/'checks/test_map10.py',X/'checks/test_independent10.py')
def jpg(image):
 buf=io.BytesIO()
 with Image.open(image)as im:im.convert('RGB').save(buf,'JPEG',quality=91,optimize=True,subsampling=0)
 return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
for site,entry in q['sites'].items():
 m=L(A/(site+'.json'));d=S/site;link(A/(site+'.json'),d/'delta.json',d/'rt/manifest.json',d/'welded/rt/manifest.json',d/'geometry.json',d/'eaves/plan.json',A/(site+'.veto.json'));assert m['display']==entry['hash'] and m['delta']==h(d/'delta.json')
 for label in ['split','welded']:
  f=A/'resolved'/(site+'-'+label+'.json');z=L(f);assert z['manifests'][0]==m['scope']['rt' if label=='split'else 'welded/rt']['manifest'];assert z['bundle']['patch']==h(X/z['corrected_source']);link(f);q['totalMapped']+=1
 for key,v in m['maps'].items():q['lane'][site+'/'+key]=v
 extras=L(d/'delta.json')['arch']['extras'];c=Counter(z['parent']for z in extras);assert len(extras)==entry['new_glass']
 for u in q['buildings']:
  if u['site']==site:u['newpart']=c[u['id']];u['part']+=u['newpart']
assert not q['veto']['different'] and not q['veto']['new_conflicts'];assert sum(v['points'][0]['geometric']=='observed' for v in q['lane'].values())==4;assert all(v['points'][0]['visual']=='inferred'for v in q['lane'].values());assert sum(t['geometric']=='observed' for v in q['lane'].values()for t in v['points'])==31
for z in q['trial']:
 u=next(t for t in L(A/'paired_readings.json')['rows'] if t['person']==z['site']+'/'+z['id']);assert u['hashes']==z['photos']and u['choice']==z['reading']and u['use']==z['use'];z['pairkey']=u['key']
for u in q['cases']:
 if not 'exp'in u:continue
 b=X/'landexp/slope'/u['site'];f=P/'slope10';image=f/'model'/(u['k']+'.png');j=image.with_suffix('.json');rec=L(j);assert rec['pose_hash']==u['pose'] and rec['model_sha']==h(b/'model.blend') and rec['sha256']==h(image);link(j,b/'metrics.json',f/'line'/(u['k']+'.json'),f/'line'/(u['k']+'_by_pair.json'));u['cut']=L(b/'metrics.json')['roi'][u['k']];u['tapergrad']=L(f/'line'/(u['k']+'.json'));u['hashes']['taper']=h(image);u['taper']=jpg(image)
for o in ['survey','complement']:
 root=P/'initial'/o;water=L(X/'vision/water.json')['rows'];morph={k['request']['id']:k['answer']for k in L(P/'initial/complement/morphology.json')}
 for t in L(root/'records.json'):
  tag=t['id']
  if o=='survey'and tag!='H27':continue
  image=root/t['file'];assert h(image)==t['sha256'];link(image);w=water[tag];q['photoReview'][tag]=dict(views=[v['name'] for v in t['images']],degrees=t['min_deg'],image=jpg(image),sha=t['sha256'],group=w['group'],single=w['single'],morph=morph.get(tag),source=o)
q['heading']={};link(X/'checks/angle10.py',X/'checks/test_angle10.py',X/'checks/test_yawBook10.py')
for site,entry in q['sites'].items():
 fn=A/'heading/cold'/(site+'.json');link(fn);e=L(fn);assert e['to']==entry['hash'] and e['from']==entry['old'] and e['delta']==h(S/site/'delta.json');assert e['source']==h(X/'checks/angle10.py')
 for ident,z in e['rows'].items():
  if z['same']:continue
  assert z['faces_equal']and z['base_equal']and z['z_equal']and z['angle_after']<.1 and z['axis_error']<2 and z['roadward']>0;q['heading'][site+'/'+ident]=z
assert set(q['heading'])==set(q['lane']);assert sum(u['near']<0 for u in q['lane'].values())==47 and sum(u['width']>18 for u in q['lane'].values())==27
print('BIND',len(q['lane']),len(q['photoReview']),len(q['checks']),len(q['attempts']),sum(t['part']>0 for t in q['buildings']))
text=json.dumps(q,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('</','<\\/');template=(D/'template10c.html').read_text();assert template.count('@@PAYLOAD@@')==1;page=template.replace('@@PAYLOAD@@',text);out=D/k/'index.html';print('BUILD',len(page),hashlib.sha256(page.encode()).hexdigest(),flush=True)
if len(sys.argv)>2:assert out.read_text()==page
else:
 with out.open('x') as f:f.write(page)