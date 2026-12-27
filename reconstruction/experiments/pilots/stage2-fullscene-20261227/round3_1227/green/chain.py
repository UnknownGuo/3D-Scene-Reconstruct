"""Recompute the three calibrated small-object branches from locked modeling masks, CPU only."""
import sys,json,base64,zlib,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
G=Path(__file__).resolve().parent;R=G.parents[1]/'round2';F=R/'fixtures'
sys.path[:0]=[str(F),str(R.parent/'assets')]
import reconstruct as A,deliver_fx as D,detect,mount,intake
from core import sites,save,load,sha
names=A.KINDS[3:]; batches=['part00','part01','part02','part03','part12']; frames={s:{} for s in sites}; receipts={}
for batch in batches:
 p=F/'pred'/(batch+'.jsonl');j=load(p.with_suffix('.ok'))
 assert j['sha256']==sha(p) and j['code']==sha(F/'detect.py') and j['weights']==detect.WEIGHT and j['prompts']==detect.PROMPTS
 assert j['input']==load(F/'inputs'/(batch+'.receipt'))
 a=[json.loads(x) for x in p.read_bytes().splitlines()];assert len(a)==j['frames']==j['input']['frames'];receipts[batch]=j['sha256']
 for r in a:
  assert r['role']=='modeling' and r['name'] not in frames[r['site']]
  frames[r['site']][r['name']]=r

def pixels(m):
 x,y,i,j=m['bounds'];w=i-x
 raw=np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(m['bits'])),np.uint8),count=(j-y)*w);assert raw.sum()==m['pixels']
 z=np.flatnonzero(raw);return set(((z//w+y)*100000+(z%w+x)).tolist())

def key(c):return frozenset((v['name'],v['index']) for v in c['supports'])
out={'batches':receipts,'sites':{},'conflicts':[],'totals':{'frames':0,**{k:Counter() for k in names}},'role':'modeling only; no new detector run'}
for site,raws in frames.items():
 sc=A.Scene(site);cams=A.geometry(site);rows,ledger,n,_,locks=D.readvotes(site,batches)
 assert len(raws)==n and len(ledger)==sum(len(q['instances']) for q in raws.values())
 idx={(r['name'],r['index']):r for r in ledger}; assert len(idx)==len(ledger)
 check={(r['name'],r['index']):r for r in rows if r['k']>=3}; rec=[];n_depth=0;gate_invalid=Counter()
 for raw in raws.values():
  cam=cams[raw['sequence']];assert cam['role']==raw['role']=='modeling' and cam['name']==raw['name'] and list(cam['shape'])==raw['shape']
  subset=[i for i,m in enumerate(raw['instances']) if m['k']>=3]
  if not subset:continue
  assert intake.frame(site,cam)['sha256']==raw['sha256']
  # Removing unrelated categories is safe because duplicate suppression is same-kind for k>=3.
  sub=dict(raw,instances=[raw['instances'][i] for i in subset]);depth=A.depth(cam);n_depth+=1
  proposed,ll=A.proposals(cam,sub,sc.ground,depth)
  for r in proposed:
   i=subset[r['index']];kk=(raw['name'],i)
   if not sc.valid(r['xy']):
    next(m for m in ll if m['index']==r['index'])['reason']='outside_water_or_occupied'
    if r['k']==3:
     x,y=2*(r['xy']-sc.origin)
     reason='out_of_bounds' if not (0<=x<sc.w and 0<=y<sc.h) else 'water' if sc.materials[sc.mat[int(y),int(x)]]=='water' else 'occupied' if sc.blocked[int(y*2),int(x*2)] else 'missing_ground'
     gate_invalid[reason]+=1
    continue
   for k in ['xy','axis','height','width','length','view']:assert np.allclose(check[kk][k],r[k],rtol=0,atol=1e-9)
   rec.append(dict(r,index=i,site=site))
  for r in ll:
   old=idx[(r['name'],subset[r['index']])];assert all(old[k]==r[k] for k in ['bounds','score','reason','k','tid','sequence'])
 assert len(rec)==len(check)
 fused,bad=A.fuse(rec);base=F/'out'/site;failed=load(base/'fallback.json');placed=[x for x in load(base/'patch.json')['extras'] if x['kind'] in names]
 expected={key(r['candidate']):r['reason'] for r in failed['failed_fits'] if r['candidate']['kind'] in names}
 expected.update({key(x['evidence']):x['id'] for x in placed})
 assert set(expected)=={key(c) for c in fused}
 assert Counter((x['name'],x['index'],x['reason']) for x in bad)==Counter((x['name'],x['index'],x['reason']) for x in failed['vote_rejections'] if x['k']>=3)
 display=load(R/'assembled_d5'/site/'display.json');present={x['id'] for x in display['extras'] if x['kind'] in names};assert present=={x['id'] for x in placed}
 stats={'frames':n,'depths_replayed':n_depth,'gate_invalid':gate_invalid,'locks':locks,'candidates':[]};out['sites'][site]=stats;out['totals']['frames']+=n
 for k,name in enumerate(names,3):
  mask=[q for q in ledger if q['k']==k];fits=[c for c in fused if c['k']==k]
  stats[name]=dict(masks=len(mask),filter=Counter(q['reason'] for q in mask),votes=sum(x['k']==k for x in rec),used=sum(len(c['supports']) for c in fits),vote_rejects=Counter(x['reason'] for x in bad if x['k']==k),fits=len(fits),installed=sum(x['kind']==name for x in placed),fit_rejects=Counter(expected[key(c)] for c in fits if expected[key(c)] not in present))
  out['totals'][name].update({k:v for k,v in stats[name].items() if isinstance(v,int)})
 for c in fused:
  reproj=D.measure(c,cams,sc.ground,{r['key']:r for r in raws.values()}); hits=sum(t['inlier'] for t in reproj); assert hits>=2 and hits>=.67*len(reproj)-.01
  m='low_bench' if c['kind']=='bench' and c['height']<.65 else c['kind'];dims=load(F/'models'/(m+'.json'))['dimensions'];L,W,H=dims
  scale=float(np.clip(((c['length']/L)**2*(c['height']/H))**(1/3),.77,1.25));why=expected[key(c)]
  try:
   v,f,u,g,feet,meta=mount.assemble(c,sc.ground);contact=D.contact_depth(cams,c,feet);D.safety(sc,c,feet,v,[],contact);assert why in present
  except ValueError as e:assert str(e)==why,(e,why)
  stats['candidates'].append(dict(kind=c['kind'],n=len(c['supports']),reprojected=hits,length=c['length'],width=c['width'],height=c['height'],template=m,scaled_dimensions=np.array(dims)*scale,scale=scale,outcome=why,angle_deg=c['angle_deg'],rms=c['residual_m']))
  if c['kind']!='picnic_table':continue
  for x in placed:
   dist=float(np.linalg.norm(c['xy']-x['xy']))
   if dist>.46:continue
   shared={};a={p['name']:p for p in x['evidence']['supports']}
   for q in c['supports']:
    n=q['name']
    if n not in a:continue
    inst=raws[n]['instances'];u=pixels(inst[q['index']]);v=pixels(inst[a[n]['index']]);shared[n]=len(u&v)/len(u|v)
   out['conflicts'].append(dict(site=site,other_id=x['id'],other_kind=x['kind'],center_separation_m=dist,shared_mask_IoU=shared,median_IoU=float(np.median(list(shared.values())))))
 print(site,stats['frames'],n_depth,len(rec),len(fused),gate_invalid,flush=True)
 save(G/('audit_'+site+'.json'),stats)
save(G/'detection.json',out)
