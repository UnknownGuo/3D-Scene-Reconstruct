"""Geometry regression on Blender's reopened local arrays and native transformed coordinates.
Both obstacle versions are included in one pair test. No claim about physical positioning.
"""
import base,sys
from base import E,P,Path,load,dump,sha,np,exchange
folder=E/'affine'/sys.argv[1];info=load(folder/'index.json');root=E/'runs'/info['source']
meta=load(root/'run.json');base.TERRAIN=P/meta['terrain'];base.lib=root/'library'
from verify_all import *
from recheck import *
from dual import close_index,nearby,quant
from build_library import csg
from collections import Counter
def restored(item,id0,deltas,mode):
 t=deltas[id0+'_A']
 if mode=='native':v=deltas[id0+'_v'].astype(float)
 else:v=world(deltas[id0+'_l'].astype(float),t)
 return v,item['f'],t
def one(s,deltas):
 ground=Actual(s)
 assert ground.version==meta['inputs'][s]['terrain']
 local=load(root/'qa'/(s+'_cars.json'))['cars']
 base_items={};roster={};known={};held={};plant={}
 for key,entry in info['objects'].items():
  if entry['site']!=s:continue
  path=P/entry['path'];assert sha(path)==entry['sha']
  q=exchange.read(path,True)
  if q['kind']=='vehicle':
   roster[q['oid']]=q
   known[q['oid']]=key
   continue
  assert not raw['items'][key]['changed']
  base_items[key]=quant((q['v'],q['f']))
  if entry['domain']=='replacement':held[q['oid']]=key
  if q['kind']=='canopy' and q['meta'].get('dual_crop'):plant[q['oid']]=(key,q['meta']['dual_crop'])
 evidence={}
 for name,(k,rec) in plant.items():
  for other in rec['replacements']:
   key=held[other] if not other.startswith('settled/')else s+'_base_'+other.split('/')[-1]
   a=base_items[k];b=base_items[key]
   assert not collide(a,b)
   dist=float(csg(*a).min_gap(csg(*b),.02));assert dist>0
   evidence[name+'--'+other]=dist
 index=close_index(base_items)
 report={}
 for mode in ['native','affine']:
  geo={};gaps=[];nom=[];failures=[];observed=Counter()
  for key,rec in local.items():
   parts=[];anchors=contacts(rec['kind']).copy();tracked=rec['kind']=='tracked'
   for j,part in enumerate(rec['ids']):
    a,f,t=restored(roster[part],known[part],deltas,mode)
    parts.append((a,f));T=a[f];g=ground.subset(T);z=ground.risers(T)
    if not len(g):failures.append([part,'off_terrain']);continue
    d=gap(T,g)
    if d<0 or hit(T,g) or hit(T,z):failures.append([part,'surface_contact',d])
    if j:
     if tracked:
      rail=template('tracked')[j][0];p=anchors[2*(j-1):2*j].copy()
      p[:,2]=rail[:,2].min()
      gaps.extend(track_gaps(t,rail,ground))
     else:
      p=anchors[j-1:j].copy();gaps.append(d)
     points=world(p,t)
     nom.extend(points[:,2]-ground(points[:,:2]))
    for label,r in nearby((a,f),index,base_items).items():
     observed['body_vs_context_or_plant']+=1
     h=collide((a,f),r)
     if h:failures.append([part,label,h])
   body=stack(parts);q=verify(*body,False)
   if q['cgal'] or q['open_edges']or q['non_manifold_edges']or q['volume']<=0:failures.append([key,'combined',q])
   geo[key]=body
  car_index=close_index(geo)
  for k,body in geo.items():
   for u,part in nearby(body,car_index,geo).items():
    if u<=k:continue
    observed['vehicle_pairs']+=1
    h=collide(body,part)
    if h:failures.append([k,u,h])
  if len(gaps)!=4*len(local) or len(nom)!=len(gaps):failures.append(['denominator',len(local),len(gaps),len(nom)])
  if gaps and not (min(gaps)>=0. and max(gaps)<=.06 and max(abs(np.asarray(nom)))<=.06):failures.append(['exceeds_6cm'])
  report[mode]=dict(vehicles=len(local),parts=len(roster),gaps=stats(gaps),nominal=stats(nom),failures=failures,candidate_pairs=observed)
  print(s,mode,len(local),'support',report[mode]['gaps'],'max nominal',max(nom,default=None),'issues',len(failures),failures[:1],flush=True)
 return dict(dual_gap_f32_m=evidence,vehicles=report)
raw=load(folder/'restore.json')
assert raw['blend_sha']==sha(folder/'transport.blend') and raw['version']==info['version'] and len(raw['items'])==len(info['objects'])
assert all(q['native_m']<.0005 and q['affine_m']<.0005 for q in raw['items'].values())
metrics={};records={}
for label,test in [('prototype',lambda q:q['template']is not None),('ordinary',lambda q:q['template']is None)]:
 arr=[q for q in raw['items'].values()if test(q)]
 metrics[label]=dict(count=len(arr),vertices=sum(q['vertices']for q in arr),native_error_m=stats(q['native_m']for q in arr),affine_error_m=stats(q['affine_m']for q in arr))
report=dict(blender=raw['version'],file_sha=raw['blend_sha'],source=info['source'],production_blend_script=info['script_sha'],
 scope='Private geometry-only reconstruction using production matrix_for and parent binding. Native Mesh.transform and float64 local×matrix_world vs float32 RT vertices. Both contexts. No materials, render, RT or final package validation.',
 prototypes=raw['prototypes'],parent_links=info['link_count'],metrics=metrics,sites=records)
with np.load(folder/'differences.npz')as deltas:
 for s in meta['requested_sites']:
  records[s]=one(s,deltas)
  dump(folder/'audit_progress.json',report)
report['passing']=not any(z['failures']for rec in records.values()for z in rec['vehicles'].values())
report['unchanged_crown_roof_pairs']=sum(len(q['dual_gap_f32_m'])for q in records.values())
report['minimum_gap_m']=min((v for q in records.values()for v in q['dual_gap_f32_m'].values()),default=None)
dump(folder/'audit.json',report)
print('FINAL',report['passing'],report['minimum_gap_m'])
assert report['passing']
