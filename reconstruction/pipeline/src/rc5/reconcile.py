from common import *
def previous(s):
 d=base(s);root=d/'t13_rerun'
 def collect(t,ren):
  out={}
  for p in t.glob('*.npz'):
   n=p.stem+'.JPG';k=ren.get(n,n);check(k in model(s),'historical input')
   a=np.load(p);rows=json.loads(str(a['dets']))
   out[k]=[(b['cid'],b['box'],b['score'],hashlib.sha256(str(b.get('mask')).encode()).hexdigest()) for b in rows]
  return out
 a=collect(d/'t07_r4/seg',mapping(s,work(s))[1]);b=collect(root/'t07_v4',load(root/'stage/name_map.json'))
 both=sorted(a.keys()&b.keys())
 rep=dict(v4=len(a),second=len(b),overlap=len(both),total=[sum(map(len,x.values())) for x in (a,b)],count_different=sum(len(a[k])!=len(b[k]) for k in both),detections_different=sum(a[k]!=b[k] for k in both),geometry_uncontrolled=True)
 for name,c in [('building',1),('water',6),('woody',3),('vehicle',7)]:
  tally=lambda x,k:sum(t[0]==c for t in x[k])
  rep[name]=[sum(tally(a,k) for k in a),sum(tally(b,k) for k in b),sum(tally(a,k)!=tally(b,k) for k in both)]
 save(work(s)/'historical_comparison.json',rep);print(s,rep)
def profiles(s):
 for tag in ('legacy_masks','trial'):
  d=work(s)/tag;z=np.load(d/'terrain.npz');water=np.load(d/'surface.npz')['src']
  H,W=z['z'].shape;tracks=[]
  for i,row in enumerate(np.linspace(10,H-11,10,dtype=int)):
   a=z['src'][row];known=(a>0)&(a!=4)
   series=lambda q:[float(x) if np.isfinite(x) else None for x in q]
   tracks.append(dict(index=i,row=row,surface=series(z['rawtop'][row]),ground=series(z['z'][row]),src=a,water=water[row],high_risk_count=(known&((z['z'][row]-z['rawlow'][row])>1)).sum()))
  save(d/'profiles.json',tracks)
if __name__=='__main__':
 for s in SITES:previous(s);profiles(s)
