from core import *
cfg0=load(P/'configs/v5/fit.json')
def fit(A,b):
 sel=np.ones(len(b),bool)
 for _ in range(3):
  if sel.sum()<cfg0['min_points']:return None
  q=np.linalg.lstsq(A[sel],b[sel],rcond=None)[0];res=abs(A@q-b);sel=res<.22
 if sel.sum()<cfg0['min_points'] or sel.mean()<.80:return None
 rmse=np.mean(res[sel]**2)**.5
 if rmse>cfg0['max_fit_rmse_m'] or np.linalg.norm(q[:2])>cfg0['max_slope']:return None
 t=np.sort(np.arctan2(A[sel,0],A[sel,1]))
 if np.diff(np.r_[t,t[0]+2*np.pi]).max()>np.deg2rad(cfg0['angular_gap_deg']):return None
 return q
def predict(raw,water,xy):
 p=np.argwhere(np.isfinite(raw)&~water)
 res=np.full(len(xy),np.nan)
 if not len(p):return res
 tree=cKDTree(p);rad=cfg0['stencil_m']*2
 for j,(t,idx) in enumerate(zip(xy,tree.query_ball_point(xy,rad))):
  if len(idx)<cfg0['min_points']:continue
  loc=p[idx];v=loc-t;dist2=(v*v).sum(1)
  if dist2.min()>(cfg0['max_gap_radius_m']*2)**2:continue
  if water[max(0,t[0]-3):t[0]+4,max(0,t[1]-3):t[1]+4].any():continue
  A=np.c_[v*.5,np.ones(len(v))];b=raw[tuple(loc.T)];q=fit(A,b)
  if q is not None:res[j]=q[2]
 return res
def window(raw,water,x,y,k,cohort):
 H,W=raw.shape;Y,X=np.mgrid[max(0,y-k//2-10):min(H,y+k//2+11),max(0,x-k//2-10):min(W,x+k//2+11)]
 ix=Y,X;test=(abs(Y-y)<=k//2)&(abs(X-x)<=k//2);tru=raw[ix][test];valid=np.isfinite(tru)
 # Frozen raw direct samples only. No precomputed trend, refined terrain or extrapolation for prediction.
 r=raw[ix].copy();r[test]=np.nan;b=water[ix].copy();b[test]=False
 ring=r[ndi.binary_dilation(test,iterations=3)&~test];ring=ring[np.isfinite(ring)]
 pred=predict(r,b,np.argwhere(test));mask=valid&np.isfinite(pred)
 hit=mask.sum()/max(1,valid.sum());err=abs((pred-tru)[mask]);ok=valid.mean()>=.8 and hit>=.8
 return dict(x=int(x),y=int(y),side_m=k*.5,cohort=cohort,n=int(valid.sum()),support=valid.mean(),coverage=hit,eligible=bool(ok),rough=float(np.ptp(np.percentile(ring,[5,95]))) if len(ring) else None,p50=float(np.median(err)) if len(err) else None,p90=float(np.percentile(err,90)) if len(err) else None,max=float(err.max()) if len(err) else None,baseline=float(np.percentile(abs(tru[valid]-np.median(ring)),90)) if len(ring) and valid.any() else None)
def run(s):
 out=folder(s);a=dict(np.load(out/'land.npz'));g=np.load(out/'grid.npz');source=a['src']
 raw=np.where((source==1)&(g['num']>=2),g['f'][1],np.nan)
 water=(a['w']!=0)|a['ambig'];H,W=raw.shape;rows=[]
 for k in cfg0['sizes']:
  for y in np.linspace(24,H-25,5,dtype=int):
   for x in np.linspace(24,W-25,6,dtype=int):
    rows.append(window(raw,water,x,y,k,'fixed' if k>5 else 'fixed_short'))
 # Preset disjoint spatial blocks. One best-covered centre per 14m block.
 density=ndi.uniform_filter(np.isfinite(raw).astype(float),5)
 for y in range(0,H-27,28):
  for x in range(0,W-27,28):
   v=density[y+11:y+17,x+11:x+17];iy,ix=np.unravel_index(np.argmax(v),v.shape)
   rows.append(window(raw,water,x+11+ix,y+11+iy,5,'cal' if (x//28+y//28)%2 else 'check'))
 report={};ok=True
 for typ in ['fixed','fixed_short','cal','check']:
  group=[r for r in rows if r['cohort']==typ];valid=[r['p90'] for r in group if r['eligible']]
  report[typ]=dict(total=len(group),eligible=len(valid),errors=quant(valid))
  if typ in ['cal','check']:ok&=len(valid)>=cfg0['dev_validate_min_each'] and max(valid,default=100)<=cfg0['road_p90_m']
 if ok:
  sel=(source==4)&(a['dist']<=1.25)&~a['ambig']&(a['cls']==2)
  # Limit work to targets near eligible direct road support.
  sel&=ndi.uniform_filter(np.isfinite(raw).astype(float),9)>.21
  loc=np.argwhere(sel);res=predict(raw,water,loc)
  use=np.isfinite(res)&(abs(res-a['h'][sel])<.35)
  ii=tuple(loc[use].T);a['src'][ii]=2;a['h'][ii]=res[use];a['dtm'][ii]=res[use]
  np.savez_compressed(out/'land.npz',**a)
 report['short_gate']=bool(ok);report['inferred_cells']=int(np.sum(a['src']==2));save(out/'windows.json',rows);save(out/'test.json',report);print(s,report)
if __name__=='__main__':
 for s in sys.argv[1:] or sites:run(s)
