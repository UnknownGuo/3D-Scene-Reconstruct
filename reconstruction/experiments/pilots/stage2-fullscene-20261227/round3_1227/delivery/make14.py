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
 snapshot=X/'native11'/site/'delta.json';link(snapshot);assert L(snapshot)['arch']==L(d/'delta.json')['arch']
 extras=L(snapshot)['arch']['extras'];c=Counter(z['parent']for z in extras);assert len(extras)==entry['new_glass']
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
R=X/'review11';Y=X/'native11';q['native']={};q['contacts']=L(R/'inherit.json');q['strong_validation']={};link(R/'inherit.json',X/'checks/compare_crowns11.py',X/'checks/inherit11.py',X/'checks/inside11.so',X/'checks/inside11.cpp',X/'checks/intersect8.cpp',X/'checks/physical11.py',X/'checks/test_physical11.py',X/'checks/test_inherit11.py',X/'checks/test_native11.py',X/'checks/test_edit11.py',X/'checks/edit11.py',X/'checks/reverse11.py',X/'checks/test_reverse11.py',X/'checks/replay11.py',X/'checks/test_replay11.py',X/'checks/direct11.py',X/'checks/test_direct11.py',X/'join/assemble11.py',X/'join/pack11.py',X/'join/pairmesh11.py',X/'checks/angle11.py',X/'checks/test_angle11.py',X/'checks/test_yawBook11.py',X/'checks/test_finish8.py',X/'checks/offline8b.py',X/'assess8/rerun.json',X/'assess8/ownership.json',X/'checks/test_book12.py')
for site,t in q['sites'].items():
 d=Y/site;fr=R/(site+'-replay.json');fp=R/(site+'-physical.json');ed=X/'edit11'/site/'verified.json';link(fr,fp,ed,d/'delta.json',d/'geometry.json',d/'verified.json',d/'rt/manifest.json',d/'welded/rt/manifest.json',d/'rt_check.json',d/'welded/rt_check.json');a=L(fr);v=L(fp);old=a['links']['matched9'];new=a['links']['native11'];assert t['hash']==old['blend']and t['rtsha']==old['rt']['manifest']and a['source']==h(X/'checks/replay11.py');assert a['max_turn']==a['max_offset']==0 and not a['routing_changes'] and a['checked_layers']==3 and a['tamper']==36
 assert new['blend']==h(d/'model.blend')==v['display']==L(ed)['source'] and v['delta']==h(d/'delta.json') and h(X/'checks/physical11.py')==v['recheck'] and all(v['control'].values());assert v['maps']==L(A/(site+'.json'))['maps']
 for scope,proof in v['scope'].items():
  assert proof['manifest']==h(d/scope/'manifest.json')==new[scope]['manifest'];assert new[scope]['checksum']==h((d/scope).parent/'rt_check.json');assert not new[scope]['mismatch']and not proof['disagreements'] and not proof['empty_meshes']and not proof['contains'];assert all(e['same_triangle']and e['same_blocker']and e['xy_error']<.0001 for e in proof['events']);assert not any(a.startswith('FX')or b.startswith('FX')for a,b in proof['clashes'])
 assert len(L(ed)['samples'])>0;assert all(t[k]==val for k,val in L(d/'verified.json')['n'].items());pilot=L(d/'delta.json')['lamp']['records'];w=[r for r in pilot if r['changed']and not r['prior']['strong']];lookup={r['id']:r for r in pilot};assert len(lookup)==a['n'];a0=v['scope']['rt'];m0=L(d/'geometry.json')['selected'];proj=t['hash'];t.update(hash=new['blend'],rtsha=new['rt']['manifest'],size=(d/'model.blend').stat().st_size);t['rt']['sha']=t['rtsha'];assert h(D/k/t['file'])==new['blend'];assert t['rt']['faces']==L(d/'rt/manifest.json')['face_count'] and t['rt']['objects']==len(a0['mesh_inventory'])
 for rec in q['lights']:
  if rec['site']!=site:continue
  u=lookup[rec['id']];assert u['reason']==rec['decision'] and u['changed']==rec['changed'];rec['strong']=u['prior']['strong'];rec['priorDeg']=u.get('prior_error_deg')
 q['native'][site]=dict(source_display=proj,source_rt=old['rt']['manifest'],new_display=t['hash'],samples=len(L(ed)['samples']),weak_count=len(w),weak_large=sum(y['prior_error_deg']>70 for y in w),impacted=sum(y=='canopy' for y in m0.values()),n=a['n'],files=a['files'],wrong=new['welded/rt']['mismatch'],original_wrong=old['welded/rt']['mismatch'],different_source=sum(e['different_source']for e in a0['events']),entries=len(a0['events']),clear=sum(e['clear']for e in a0['events']),tamper=a['tamper'])
 fk=R/(site+'-flipped.json');chosen=[r['id']for r in pilot if r['changed']and r['prior']['strong']]
 if chosen:
  z=L(fk);link(fk);assert z['model']==new['blend']and set(chosen)==set(z['decisions'])and not z['else_different']and all(r['unmodified']and not r['changed']and r['reason']=='multi_view_conflict'for r in z['decisions'].values());q['strong_validation'][site]=z
assert sum(v['samples'] for v in q['native'].values())==26;assert sum(v['original_wrong']for v in q['native'].values())==6
for t in q['cases']:
 if 'exp'not in t:continue
 f=R/(t['k']+'_direct.json');link(f);t['direct']=L(f)

import numpy as np
link(X/'checks/test_arms12.py',X/'checks/test_native_views12.py',X/'checks/test_delivery12.py',X/'checks/test_line.py',X/'checks/test_cliffviews12.py',X/'checks/test_fillet12b.py',X/'checks/test_filletmaps12b.py',X/'land/bindFillet12b.py',X/'land/fillet12b.py',X/'checks/readcam.py',X/'checks/first_surface.py',X/'checks/gradients.py',X/'checks/compare12.py',X/'checks/grad12.py',X/'checks/loc12.py',X/'checks/pairs7.py',R/'imagecheck12.json')
q['rerender']=L(R/'imagecheck12.json');assert sum(z['pixels']for z in q['rerender'].values())==703 and max(z['max']for z in q['rerender'].values())==1
for t in q['cases']:
 s=t['site'];key=t['k'];fn=key+'.png';loc=R/'locator12'/(s+'_R3.json');link(loc);assert L(loc)['rows'][key]==t['first']['R3'];base=P/('wall12_original'if 'exp' in t else 'registered12');im=base/'model'/fn;meta=im.with_suffix('.json');link(meta,base/'registry.json');a=L(meta);n=q['rerender'][key];assert n['new']==a['sha256']==h(im)==h(D/k/'views/after'/fn);assert n['old']==t['hashes']['after']and n['pose']==a['pose_hash']==t['pose'];assert a['script']==h(X/'checks/readcam.py')and n['model']==a['model_sha']==q['sites'][s]['hash'];assert h(base/'photo'/fn)==t['hashes']['photo'];t['after']=jpg(im);t['hashes']['after']=n['new'];t['maxpx']=max(t['maxpx'],a['max_KRT_px'])
 if 'exp' not in t:continue
 p0=base/'line'/(key+'.json');pairs0=base/'line'/(key+'_by_pair.json');x0=base/'line'/(key+'_after.npz');t['nativeGrad']=L(p0);link(p0,pairs0,x0);assert L(pairs0)==t['pairs'];assert all(t['grad'][c]==b for c,b in t['nativeGrad'].items() if c not in ('new','old_map','new_map','scope'));assert t['nativeGrad']['new']==n['model'];v=X/'landexp/fillet12b'/s;link(v/'metrics.json');t['edgecase']=L(v/'metrics.json')['roi'][key];t['wall']={};hits={'original':np.load(x0)['hit']};
 for md in ['shape','coat','both']:
  d=P/('wall12_'+md);p1=d/'line'/(key+'.json');p2=d/'line'/(key+'_direct.json');p3=d/'model'/fn;x=d/'line'/(key+'_after.npz');prov=p3.with_suffix('.json');link(p1,p2,prov,x,v/md/'map.json');before=L(p2);after=L(p1);rec=L(prov);assert rec['pose_hash']==t['pose']==before['pose']==after['pose'];assert rec['sha256']==h(p3);assert before['new']==after['new']==rec['model_sha']==h(v/md/'model.blend');assert before['new_map']==h(x)==after['new_map'] and before['old_map']==h(x0);hits[md]=np.load(x)['hit'];t['wall'][md]=dict(d5=after,r3=before,faces=int((hits['original']!=hits[md]).sum()));t[md]=jpg(p3);t['hashes'][md]=h(p3)
 assert np.array_equal(hits['original'],hits['coat']) and np.array_equal(hits['both'],hits['shape'])
print('FRAMES',len(q['rerender']),'NATIVE SITES',len(q['native']),sum(t['weak_large']for t in q['native'].values()),flush=True)

S=Y;q['heading']={};link(X/'checks/angle11.py',X/'checks/test_angle11.py',X/'checks/test_yawBook11.py')
for site,entry in q['sites'].items():
 fn=R/'heading/cold'/(site+'.json');link(fn);e=L(fn);assert e['to']==entry['hash'] and e['from']==entry['old'] and e['delta']==h(S/site/'delta.json');assert e['source']==h(X/'checks/angle11.py')
 for ident,z in e['rows'].items():
  if z['same']:continue
  assert z['faces_equal']and z['base_equal']and z['z_equal']and z['angle_after']<.1 and z['axis_error']<2 and z['roadward']>0;q['heading'][site+'/'+ident]=z
assert set(q['heading'])==set(q['lane']);assert sum(u['near']<0 for u in q['lane'].values())==47 and sum(u['width']>18 for u in q['lane'].values())==27
print('BIND',len(q['lane']),len(q['photoReview']),len(q['checks']),len(q['attempts']),sum(t['part']>0 for t in q['buildings']))

tested=X/'rf_native11/checked.json';added=X/'extra_native11/summary.json';link(tested,added,X/'checks/test_rf_n12.py',X/'checks/test_extra12.py',X/'checks/rf_n12.py',X/'checks/extra_native11.py',X/'join/eave_plan12.py');assert q['rf']==L(tested)['stats'];assert q['plus']==L(added)['results'];names=('42','73');plans={}
for site,t in q['sites'].items():
 f=X/'eaves12'/site/'plan.json';link(f);e=L(f);assert e['code']==h(X/'join/eave_plan12.py') and e['radio']==t['rtsha'] and e['welded']==h(Y/site/'welded/rt/manifest.json');assert L(tested)['inputs'][site]['new']==t['rtsha'];plans[site]={u['name']:u['probe']for u in e['edges'] if 'probe' in u}
assert {(s,i)for s,v in plans.items()for i in v}=={(v['site'],v['id'])for v in q['probes']}
for z in q['probes']:
 site=z['site'];name=z['id'];extra=z['extra'];file=name+'.json';f=X/('extra_native11'if extra else 'rf_native11')/site/file;a=L(f);data=a['trials'];z['previous_digest']=z['digest'];z['digest']=h(f)
 if extra:
  assert a['code']==h(X/'checks/extra_native11.py')and a['plan']==h(X/'eaves12'/site/'plan.json')and a['probe']==plans[site][name];b=[[int(data[n][m]['pass_physics'])for m in ('welded','split')]for n in names]
 else:
  old=X.parent/'round2'/'control7'/site/file;raw=L(old)['trials'];assert a['old']==h(old) and a['runner']==h(X/'checks/rf_n12.py')and a['probe']==L(old)['probe'];assert a['inputs']==L(tested)['inputs'][site];b=[[int(raw[n]['parent']['pass_physics']),int(data[n]['pass_physics']),int(raw[n]['split']['pass_physics'])]for n in names]
 assert b==z['scores'] and z['lost']==any(y[0]and not y[1]for y in b)
print('RAYTRACE',len(q['probes']),sum(z['extra']for z in q['probes']),flush=True)



q['supportCheck']={};nat=X/'native11';diag=X/'stem13';tag='a_full';sub=diag/tag;fix=L(sub/'verdict.json');study=X/'stemstudy12';frames=L(study/'direct.json');trunks=L(study/'fit13.json');p13=L(sub/'physical.json');base=L(X/'review11'/('a_full-physical.json'));assert fix['base']==q['sites'][tag]['hash']and fix['blend']==h(sub/'model.blend');assert len(fix['changed'])==10 and set(fix['samples'])==set(frames['rows'])==set(trunks['rows']);assert p13['maps']==base['maps']and p13['display']==fix['blend'];assert len(fix['samples'])==75
link(sub/'physical.json',sub/'verdict.json',study/'direct.json',study/'fit13.json',study/'native11/a_full-s.json',study/'native11/a_full-w.json',X/'join/holdxy13.py',X/'checks/physical13.py',X/'checks/test_support13.py',X/'checks/test_holdxy13.py',X/'checks/fit13.py',X/'checks/apply13.py',X/'checks/measure12.py',X/'checks/displaystem12.py',X/'checks/detectStem12.py',X/'checks/test_fit13.py',X/'checks/test_rf_stem13.py',X/'checks/rf_stem13.py')
for side in ['rt','welded/rt']:
 path=sub/side;link(path/'manifest.json',path.parent/'rt_check.json');w=p13['scope'][side];v=base['scope'][side];assert v['events']==w['events']and sorted(v['clashes'])==sorted(w['clashes']) and len(w['stem_hits'])==75 and len(v['stem_hits'])==12 and not w['contains']and not w['disagreements'];assert w['manifest']==h(path/'manifest.json')==L(path.parent/'rt_check.json')['file_sha256']['manifest.json'];assert set(row[1]for row in w['stem_hits'])==set(fix['samples'])
test=next(rec for rec in q['probes']if rec['site']==tag);f=X/'rf_stem13'/tag/(test['id']+'.json');link(f);assert L(f)['inputs']['new']==p13['scope']['rt']['manifest']and all(a['pass_physics']for a in L(f)['trials'].values());assert sum(k['rt']for k in frames['rows'].values())==12 and sum(k['display']for k in frames['rows'].values())==65
q['supportCheck']=dict(ledger=fix,base=frames['rows'],fit=trunks['rows'],split=p13['scope']['rt']['manifest'],trial=test['id'],entries=len(w['events']),beam=sum(u['clear']for u in w['events']))
from rtmodel import readmesh
for key in ('FX00002','FX00005'):
 src=X/'green/rt_candidates'/(key+'.npz');link(src);m0=np.load(src)
 for side in ['rt','welded/rt']:
  root=nat/'plymouth'/side;o=next(e for e in L(root/'manifest.json')['objects']if e['id']==key);a0,f0=readmesh(root/o['mesh']);assert np.array_equal(a0,m0['v'])and np.array_equal(f0,m0['f'])
print('LINKS',len(q['checks']),len(fix['samples']),flush=True)
link(sub/'verified.json',X/'join/stemRead13.py');assert L(sub/'verified.json')['model']==fix['blend'] and L(sub/'verified.json')['code']==h(X/'join/stemRead13.py');print('OK',test['id'],flush=True)
link(X/'checks/test_pack13.py',X/'checks/test_delivery12.py',D/'prepare12.py',D/'template14.html',Path(__file__).resolve())
assert len({(c['site'],c['id']) for c in q['probes']})==len(q['probes'])==981
q['rfCohorts']={}
for kind,extra in [('fixed',False),('added',True),('combined',None)]:
 rows=[z for z in q['probes'] if extra is None or z['extra']==extra]
 counts=[sum(a and not b for a,b,*_ in z['scores'])for z in rows]
 q['rfCohorts'][kind]=dict(n=len(rows),once_or_more=sum(x>0 for x in counts),both=counts.count(2))
for site in q['sites']:
 assert h(X/'native11'/site/'model.blend')==q['sites'][site]['hash']
link(X/'checks/test_review14.py')
print('RF COHORTS',q['rfCohorts'])
text=json.dumps(q,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('</','<\\/');template=(D/'template14.html').read_text();assert template.count('@@PAYLOAD@@')==1
for name,field in [('FIXED','fixed'),('EXTRA','added'),('UNION','combined')]:
 item=q['rfCohorts'][field];second='INTER'if name=='UNION'else name+'2'
 template=template.replace('@@'+name+'@@',str(item['once_or_more'])).replace('@@'+second+'@@',str(item['both']))
page=template.replace('@@PAYLOAD@@',text);out=D/k/'index.html';print('BUILD',len(page),hashlib.sha256(page.encode()).hexdigest(),flush=True)
if len(sys.argv)>2:assert out.read_text()==page
else:
 with out.open('x') as f:f.write(page)