"""Ground support, separate connected water levels and bounded display fill; all arrays south to north."""
from core import *
from operators import smooth
def waterbody(s,p,d):
 out=folder(s)
 v=np.load(out/'water.npz')
 return v['w'],v['level'],load(out/'water.json')['bodies'],v['un']
def constrained(a,e,trend,cover):
 # Cell-centred graph Laplacian on 2x2 stencils. Remove water, unresolved areas and discontinuities.
 valid=e&np.isfinite(a);fixed=a.copy();fixed[~e]=np.nan
 if not valid.any():return fixed
 val=extend(a,valid)
 local=ndi.gaussian_filter(val,1.8)
 ids=np.arange(e.size).reshape(e.shape)
 u=np.stack((ids[:-1,:-1],ids[1:,:-1],ids[1:,1:],ids[:-1,1:]),axis=2).reshape(-1,4)
 use=e.ravel()[u].all(1)&~valid.ravel()[u].all(1)&(np.ptp(val.ravel()[u],axis=1)<1.05)
 u=u[use];x=np.flatnonzero(e&~valid)
 if len(u):
  prior=local.ravel()[u].mean(1)
  ret=smooth(u,fixed.astype('d').ravel(),prior,prior,np.full(len(u),.023)).reshape(a.shape)
 else:ret=fixed
 # Open edges without a stencil are only admissible as nearby placeholders.
 q=e&~np.isfinite(ret)&(ndi.distance_transform_edt(~valid)<=4)
 ret[q]=val[q]
 cap=cover
 ret[(~valid)&np.isfinite(cap)&(ret>cap+.35)]=np.nan
 ret[~e]=np.nan
 return ret
def measure(d,p,wet):
 z=p['z'];g=p['grade'];good=p['good'];q=d['vote'];aux=d['aux']/255.
 f=d['f'];n=d['num'];rgb=d['rgb'].astype(float)
 dz=z-g;obj=((q[:,:,0]>.34)|(aux[:,:,0]>.55))&(dz>1.6)
 tree=((q[:,:,2]>.25)|(aux[:,:,2]>.38))&(dz>1)
 car=(q[:,:,6]>.28)|(aux[:,:,6]>.38)
 solid=good&~wet
 med=extend(z,solid);ref=ndi.median_filter(med,5)
 # Continuous ramps are ground even when grey opening undercuts a narrow dam.
 rough=abs(med-ref);res=ndi.uniform_filter(np.minimum(rough,2),5)
 stable=solid&(rough<.38)&(res<.26)&~obj&~tree&~car
 base=stable&(dz<.85)&(dz>-.9)
 slope=stable&~((q[:,:,0]>.32)|(aux[:,:,0]>.48))&(abs(dz)<7)
 # Grow through observed cells only, no elevation jump across a curb/wall.
 reach=base.copy()
 for j in range(75):
  hi=ndi.maximum_filter(np.where(reach,z,-1e4),3);lo=ndi.minimum_filter(np.where(reach,z,1e4),3)
  ext=slope&(z<hi+.42)&(z>lo-.42)
  if not (ext&~reach).any():break
  reach|=ext
 # Suppress ground fragments isolated under foliage, vehicles or on roofs
 known=keep(reach&~car&~wet,6)
 veg=((q[:,:,3]>.34)|(aux[:,:,3]>.35)|((rgb[:,:,1]>rgb[:,:,0]*1.07)&(rgb[:,:,1]>rgb[:,:,2]*1.15)))&known
 return np.where(known,z,np.nan),veg
def run(s):
 out=folder(s);d=dict(np.load(out/'grid.npz'));p=dict(np.load(out/'plane.npz'));o,shape=properties(rect(s))
 w,level,bodies,un=waterbody(s,p,d);wet=w>0
 if (out/'evidence.npz').exists():d['vote']=np.load(out/'evidence.npz')['per']/np.maximum(d['num'][:,:,None],1)
 a,veg=measure(d,p,wet|un);known=np.isfinite(a)
 z=p['z'];g=p['grade'];v=p['v'];edge=np.zeros(shape,bool);edge[[0,-1]]=True;edge[:,[0,-1]]=True
 dist=ndi.distance_transform_edt(~known)*.5
 e=p['e']&~wet&~un
 # Inference may not extrapolate past the measured boundary
 risk=(dist>12)&(v[:,:,3]==0)
 exterior=ndi.binary_propagation((edge|~p['e'])&risk,mask=risk)
 e&=~exterior&((dist<18)|(v[:,:,1]>=2)|known)
 e|=known&p['e']
 cap=np.where((v[:,:,3]>1)&np.isfinite(p['zl']),p['zl']+.12,np.nan)
 h=constrained(a,e,g,cap)
 # Only close internal unsupported speckles as display; never overwrite measured source.
 hole=ndi.binary_fill_holes(np.isfinite(h)|wet)&~wet&~un&~np.isfinite(h)&p['e']
 repair=hole&~keep(hole,80)&~np.isfinite(cap)
 h[repair]=extend(h)[repair]
 # A second solution pulls mildly inconsistent gaps toward observed depth, and only changes display support.
 near=extend(h)
 weak=e&~np.isfinite(h)&np.isfinite(cap)&(abs(near-p['zl'])<=1.)
 trial=h.copy();trial[weak]=p['zl'][weak]
 for _ in range(5):
  means=ndi.gaussian_filter(np.nan_to_num(trial),.88)/np.maximum(ndi.gaussian_filter(np.isfinite(trial).astype(float),.88),.001)
  mod=weak|(np.isfinite(h)&~known&ndi.binary_dilation(weak,iterations=2))
  trial[mod]=means[mod]
  trial[weak]=np.minimum(cap[weak],.5*(cap[weak]+means[weak]))
  trial[mod&np.isfinite(cap)]=np.minimum(trial[mod&np.isfinite(cap)],cap[mod&np.isfinite(cap)]+.25)
 h=trial
 finite=np.isfinite(h)
 surface=finite&~known
 neigh=ndi.uniform_filter((known&~veg).astype('f'),9)
 # No inferred contact claim at this stage. Apply only validated strata downstream.
 src=np.where(finite,np.where(known,np.where(veg,3,1),4),0).astype('u1')
 rgb=np.where((d['num']>=2)[:,:,None],d['rgb'],p['rgb']).astype('f')
 R,G,B=rgb.transpose(2,0,1)
 green=(G>R*.98)&(G>B*1.11)&(G-B>6)
 grass=ndi.gaussian_filter((green|(d['vote'][:,:,3]>.26)|(p['aux'][:,:,3]>75)|veg).astype('f'),1.45)
 soil=ndi.gaussian_filter(((R>B*1.24)&(R>G*1.1)&(R-G>8)).astype('f'),1.6)
 color=np.where(grass>.39,4,np.where(soil>.42,5,2));color[veg]=4
 # Transfer only from known neighbourhood; no road extension across a water body.
 color=extend(color,known);color[~finite]=0
 color[finite&(dist>7)&(v[:,:,2]<2)]=0
 color[wet]=6
 alt=extend(h,finite)
 r=np.where(p['good'],p['z']-alt,0)
 img(out/'land.png',np.concatenate([np.array([[0,0,0],[0,0,0],[133,133,139],[32,71,30],[107,177,85],[150,120,80],[60,110,200]])[color],np.array([[0,0,0],[23,154,141],[210,169,62],[70,176,62],[199,70,128]])[src]+np.stack([wet*34,wet*90,wet*200],2),np.stack([np.clip(r*15,0,250),np.clip(r*40,0,240),np.clip(r*3,0,255)],2)],1))
 assert not (finite&wet).any() and np.array_equal(h[known&finite],a[known&finite])
 np.savez_compressed(out/'land.npz',h=h,z=z,dtm=alt,src=src,cls=color,w=w,level=level,a=a,r=r,dist=dist,cap=cap,ambig=un)
 report=dict(site=s,ground=np.bincount(src.ravel(),minlength=5),water=np.bincount(w.ravel(),minlength=5),bodies=bodies,area=e.size,unresolved=int(un.sum()),original_cells=int((finite|wet).sum()))
 save(out/'land.json',report);print(s,report['ground'],report['water'],np.percentile(alt,[0,10,50,90,100]))
if __name__=='__main__':
 for s in sys.argv[1:] or sites:run(s)
