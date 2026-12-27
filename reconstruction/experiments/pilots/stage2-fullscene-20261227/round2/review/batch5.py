"""Unmodified primary fixed roster; separate, pre-ray geometric reindex if parent IDs out of bounds. Split edge on/off and welded controls."""
import numpy as np
import sys,os,json,hashlib
from pathlib import Path
from probes import scenario,roof_cases,water_probe,dr
from rtlinks import geom,probes,visible,test,jsonready,unit
from probe_metal import targets
from core import load,P,sha,req
from rtmodel import readmesh
R=Path(__file__).resolve().parents[1];dr.set_thread_count(2)

def remap(src,k,q):
 md,o,t,v,f,tr,g,n,ar,good,_=geom(src,k)
 if max(q['primitive'],q.get('wall_primitive',0))<len(f):return None
 target=q['target'];hits=[]
 if q['test']=='specular':
  distance=np.abs(np.einsum('ij,ij->i',target-tr[:,0],n))
  for i in np.where(good & (distance<.0001))[0]:
   p=tr[i];uv=np.linalg.lstsq((p[1:]-p[0]).T,target-p[0],rcond=None)[0];w=np.r_[1-uv.sum(),uv]
   if w.min()>1.e-5 and abs(n[i]@q['surface_normal'])>.99999:hits.append(dict(primitive=int(i)))
 else:
  a,b=q['edge_xyz'];ix=np.where((np.linalg.norm(tr-a,axis=2)<.0001).any(1)&(np.linalg.norm(tr-b,axis=2)<.0001).any(1))[0]
  if len(ix)==2 and good[ix].sum()==1:
   i=int(ix[good[ix]][0]);j=int(ix[~good[ix]][0]);shared=np.intersect1d(f[i],f[j]);
   if len(shared)==2 and np.linalg.norm(v[shared].mean(0)-target)<.0001 and md['roles'][t['role'][j]]in ('wall','parapet','step'):hits.append(dict(primitive=i,wall_primitive=j))
 return dict(status='unique' if len(hits)==1 else 'unresolved',candidates=hits,parent_triangles=len(f),method='pre-solver point/interior + normal or both endpoints on same oriented parent edge; 0.1mm',parent_sha=o['tri_sha256'])

def bound(b,rt,m,k,q,samples,seed,enable=True):
 split=k in m.get('split_entities',{})
 if split:return test(*b,m['entities'][k]['children'],q,samples,seed,edge=enable and q['test']=='diffraction',split=rt)
 return test(*b,k,q,samples,seed)

def compare(folder):
 folder=folder.resolve();rt=folder/'rt';m=load(rt/'manifest.json');site=m['site'];src=R.parent/'integrated'/site/'rt';old=load(R.parent/'terrain/paired_v2'/site/'physics.json');roster=roof_cases(P/'qa/r04',site);historical={(x['object'],x['kind']):x['candidate']['pass_physics'] for x in old['roof']};req(list(roster)==list(historical),'fixed probe denominator/order mismatch')
 before={o['id']:o for o in load(src/'manifest.json')['objects']};now={o['id']:o for o in m['objects']};rebind={}
 for (k,ty),(q,ns,seed,path) in roster.items():
  item=m['entities'][k];newhash=item['source_welded_triangles'] if k in m['split_entities'] else now[k]['tri_sha256'];req(newhash==before[k]['tri_sha256'],'changed welded face order');rebind[k+ty]=remap(src,k,q)
 (folder/'pretrace.json').write_text(json.dumps(rebind,indent=2));a=scenario(src);b=scenario(rt);dr.set_thread_count(2)
 result=dict(site=site,threads=dr.thread_count(),old_sha=sha(src/'manifest.json'),candidate_sha=sha(rt/'manifest.json'),frequency_hz=3500000000,pretrace_sha=sha(folder/'pretrace.json'),fixed=[],additional=[],declared_splits=list(m['split_entities']),specular=[],extra_targets=[],scope='simulated probes, no measured channel validation')
 def flush():
  p=folder/'rf.partial';p.write_text(json.dumps(result,default=jsonready,ensure_ascii=False,indent=1,allow_nan=False));
 for (k,ty),(q,ns,seed,path) in roster.items():
  record=dict(object=k,kind=ty,probe=q,old_pass=historical[k,ty],roster_sha=sha(path),baseline=test(*a,k,q,ns,seed),candidate=bound(b,rt,m,k,q,ns,seed));record['regression']=bool(record['baseline']['pass_physics'] and not record['candidate']['pass_physics']);result['fixed'].append(record)
  rp=rebind[k+ty]
  if rp and rp['status']=='unique':
   corrected=dict(q,**rp['candidates'][0]);record['reindexed']=dict(pretrace=rp,baseline=test(*a,k,corrected,ns,seed),candidate=bound(b,rt,m,k,corrected,ns,seed))
  print(site,k,ty,record['baseline']['pass_physics'],record['candidate']['pass_physics'],flush=True);flush()
 result['water']=water_probe(a,b,R.parent/'terrain/out_v2'/site/'review.npz',m['material_names'].index('water'));flush()
 with np.load(rt/'topology/split_membership.npz')as mapping:
  for k,split in m['split_entities'].items():
   rec=dict(object=k,trials=[],paired=False);result['additional'].append(rec);face2mat={int(i):now[n]['material'] for n in split['shape_ids'] for i in mapping[n+'_face']};
   try: spec,cases=probes(src,k)
   except ValueError as exc:
    if 'no truly sloped roof' not in str(exc):raise
    spec=[];cases=[]
   # Never borrow an unrelated wedge. Require both actual parent triangles to have different labels.
   picks=[q for q in cases if face2mat[q['primitive']]!=face2mat[q['wall_primitive']]]
   rec.update(proposals=len(cases),actual_seams=len(picks));candidates,gate=visible(a[0],picks);rec['visibility']=gate
   if candidates:
    p=candidates[0];rec.update(probe=p,materials=[face2mat[p['primitive']],face2mat[p['wall_primitive']]])
    for seed in (42,73):
     weld=test(*a,k,p,262144,seed);off=bound(b,rt,m,k,p,262144,seed,False);on=bound(b,rt,m,k,p,262144,seed,True)
     good=weld['pass_physics'] and on['pass_physics'];tr=dict(seed=seed,welded=weld,off=off,on=on,paired=good)
     if good:tr.update(delta_gain_db=on['best']['gain_db']-weld['best']['gain_db'],delta_delay_ns=on['best']['delay_ns']-weld['best']['delay_ns'])
     rec['trials'].append(tr)
    rec['paired']=all(t['paired']for t in rec['trials'])
   else:rec['reason']='no visible material seam among registered roof-wall proposals; no claim'
   print(site,k,'actual seam',len(picks),rec['paired'],flush=True);flush()
   for n in split['shape_ids']:
    if now[n]['material'] not in ['roof_metal','glass','metal']:continue
    sr=dict(object=k,component=n,trials=[]);result['specular'].append(sr)
    try:choices=list(targets(src,k,mapping[n+'_face']))
    except ValueError as exc:sr['reason']=str(exc);continue
    vis,_=visible(a[0],choices);sr['visible']=len(vis)
    if not vis:continue
    q=vis[0];sr['probe']=q
    for seed in (42,73):sr['trials'].append(dict(seed=seed,baseline=test(*a,k,q,262144,seed),split=bound(b,rt,m,k,q,262144,seed)))
    flush()
 flush();(folder/'rf.partial').replace(folder/'baseline5.json')

def stream(folder):
 folder=folder.resolve();rt=folder/'rt';m=load(rt/'manifest.json');now={o['id']:o for o in m['objects']};dest=folder/'shots';dest.mkdir(exist_ok=True);b=scenario(rt);dr.set_thread_count(2);binding=sha(rt/'manifest.json');impl=sha(__file__);import time
 start=time.monotonic();count=0
 for x in load(folder/'display.json')['extras']:
  if x['id'] not in now or x['material'] not in ('glass','metal','roof_metal'):continue
  k=x['id'];path=dest/(k+'.json');claim=path.with_suffix('.claim');
  if path.exists():continue
  try:claim.touch(exist_ok=False)
  except FileExistsError:continue
  v,f=readmesh(rt/now[k]['mesh']);t=v[f].astype(float);cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);size=np.linalg.norm(cross,axis=1);D=unit(cross);idx=np.argsort(-size,kind='stable');queries=[]
  for i in idx[:24]:
   normal=D[i];w=unit(t[i,1]-t[i,0]);pt=t[i].mean(0);queries.append(dict(test='specular',primitive=int(i),target=pt,tx=pt+1.4*(normal-.25*w),rx=pt+1.4*(normal+.25*w)))
  probes1,gate=visible(b[0],queries);row=dict(object=k,kind=x['kind'],visible=len(probes1))
  if probes1:row.update(probe=probes1[0],result=test(*b,k,probes1[0],262144,42))
  tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(dict(site=folder.name,sha=binding,source=impl,result=row),default=jsonready,allow_nan=False));tmp.replace(path);claim.unlink();count+=1
  if count==1 or not count%5:print('observed',k,count,'sec',round(time.monotonic()-start,2),flush=True)

def collect(folder):
 p=folder/'shots';rec=load(folder/'baseline5.json');m=load(folder/'rt/manifest.json');rtsha=sha(folder/'rt/manifest.json');req(rec['candidate_sha']==rtsha,'stale');roster=[x['id']for x in load(folder/'display.json')['extras'] if not x.get('rt_omit')and x['material'] in ('glass','metal','roof_metal')];req(not list(p.glob('*.claim'))and {f.stem for f in p.glob('*.json')}==set(roster),'incomplete shots');req(not (folder/'rf.json').exists()and not rec['extra_targets'],'not fresh')
 for k in roster:
  q=load(p/(k+'.json'));req(q['sha']==rtsha and q['site']==folder.name and q['result']['object']==k and q['source']==sha(__file__),'shot drift');rec['extra_targets'].append(q['result'])
 rec.update(batch_code=sha(__file__),baseline=sha(folder/'baseline5.json'));out=folder/'rf.temp';out.write_text(json.dumps(rec,allow_nan=False,indent=1));out.replace(folder/'rf.json');print(len(roster),'rebound')
if __name__=='__main__':{'core':compare,'shots':stream,'pack':collect}[sys.argv[1]](Path(sys.argv[2]))
