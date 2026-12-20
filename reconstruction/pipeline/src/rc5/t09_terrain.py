"""Conservative ground anchors. Prediction uses local slopes and opposing supports."""
from t08_fuse import *
from scipy.spatial import cKDTree
def rankmap(g,z,shape,q=.25):
 j=g[:,1]*shape[1]+g[:,0];idx=np.lexsort((z,j));key,start,n=np.unique(j[idx],return_index=True,return_counts=True)
 ret=np.full(shape,np.nan,'f');ret.flat[key]=z[idx[start+np.floor((n-1)*q).astype(int)]]
 return ret
def anchors(raw,water):
 h=raw.copy();h[water]=np.nan
 lo=nd.minimum_filter(np.nan_to_num(h,nan=1e5),size=15)
 floor=nd.maximum_filter(np.where(lo==1e5,-1e5,lo),size=15)
 test=np.isfinite(h)&(h-floor<=.8)
 h[~test]=np.nan
 return h
def predict(a,water,ask):
 pts=np.argwhere(np.isfinite(a)&~water);tgt=np.argwhere(ask&~water)
 out=np.full(a.shape,np.nan,'f');why=np.zeros(a.shape,'u1')
 if len(pts)<6 or not len(tgt):return out,why
 tree=cKDTree(pts)
 for j in range(0,len(tgt),2500):
  q=tgt[j:j+2500];dist,ids=tree.query(q,k=min(36,len(pts)))
  # Supplement one-sided nearest neighbours with supports from a surrounding ring.
  angles=np.arange(12)*np.pi/6
  circle=np.stack([np.cos(angles),np.sin(angles)],1)
  more=tree.query(q[:,None]+np.minimum(dist[:,0,None,None]+4,24)*circle[None])[1]
  ids=np.sort(np.column_stack([ids,more]),1)
  dist=np.linalg.norm(pts[ids]-q[:,None],axis=2)
  dist[:,1:][ids[:,1:]==ids[:,:-1]]=1e6
  p=pts[ids];height=a[p[:,:,0],p[:,:,1]];delta=p-q[:,None]
  visible=dist<=26
  for step in range(1,26):
   u=np.rint(q[:,None]+delta*(step/26)).astype(int)
   visible &= ~water[u[:,:,0],u[:,:,1]]
  D=np.concatenate([delta*.5,np.ones((*dist.shape,1))],axis=2)
  weights=visible/(1+dist**2)
  def solve(w):return np.linalg.solve(D.transpose(0,2,1)@(D*w[:,:,None])+np.eye(3)*1e-6,(D.transpose(0,2,1)@(height*w)[:,:,None]))[:,:,0]
  co=solve(weights)
  resid=abs((co[:,None]*D).sum(2)-height)
  use=visible&(resid<.48);co=solve(use/(1+dist**2))
  # No free propagation across steps, and no peripheral extrapolation.
  around=np.all(np.any((delta<=0)&use[:,:,None],1)&np.any((delta>=0)&use[:,:,None],1),1)
  ok=around&(use.sum(1)>=6)&(np.linalg.norm(co[:,:2],axis=1)<1)&(np.sum(visible&~use,1)<=3)
  out[tuple(q[ok].T)]=co[ok,2];why[tuple(q[ok].T)]=2
 return out,why
def raw_data(s,out):
 v=np.load(out/'votes.npz');p=v['xyz'];o,shape=properties(rect(s));g=grid(p[:,:2],o)
 lab=v['lab'];a=v['aux'];cnt=count(g,shape,slice(None));obj=np.isin(lab,[1,3,7])|np.isin(a,[3,6])|(lab==6)
 land=(np.isin(lab,[2,5])|np.isin(a,[2,5]))&~obj
 veg=((a==4)|(lab==4))&~obj
 uncertain=(lab==0)&(a==0)
 z=rankmap(g[land],p[land,2],shape);z[count(g,shape,land)<3]=np.nan
 canopy=rankmap(g[veg],p[veg,2],shape,.5)
 return dict(raw=z,veg=canopy,cnt=cnt,obj=count(g,shape,obj),unknown=count(g,shape,uncertain),rawlow=rankmap(g,p[:,2],shape,.10),rawtop=rankmap(g,p[:,2],shape,.90),blocked=count(g,shape,(lab==1)&(v['low']>0)))
def run(s,mode,batch='rc5-dev'):
 out=work(s,batch)/mode;data=raw_data(s,out)
 water=np.load(out/'surface.npz')['src']>0
 a=anchors(data['raw'],water);known=np.isfinite(a)
 z,src=predict(a,water,~known);src[known]=1;z[known]=a[known]
 interior=nd.binary_fill_holes((src>0)|water)&~water&(src==0)
 src[interior]=4
 c=nd.distance_transform_edt(~known,return_distances=False,return_indices=True)
 if known.any():z[interior]=a[tuple(c[:,interior])]
 else:src[:]=0
 veg=data['veg'];visible=(src==0)&np.isfinite(veg)&~water
 src[visible]=3;z[visible]=veg[visible]
 check(np.isfinite(z[src>0]).all() and not np.any((src>0)&water),'bad surface')
 np.savez_compressed(out/'terrain.npz',**data,z=z,src=src,water=water)
 report=dict(site=s,mode=mode,source_counts=np.bincount(src.ravel(),minlength=5),with_points=(data['cnt']>0).sum(),unknown_points=data['unknown'].sum(),low_building_hit_cells=(data['blocked']>0).sum(),anchors_removed=((~known)&np.isfinite(data['raw'])).sum(),low_terrain_overlap=((data['blocked']>0)&known).sum())
 reasons=np.select([data['obj']>0,data['unknown']>0,data['cnt']>0],[1,2,3],default=4)
 report['inferred_reasons_object_unknown_other_gap']=np.bincount(reasons[src==2],minlength=5)
 if batch=='rc5-dev':
  prev=np.load(base(s)/'t09_dtm.npz')['src'][:-1,:-1]
  report['old_inferred_reasons']=np.bincount(reasons[prev==2],minlength=5)
 save(out/'terrain.json',report);print(s,report['source_counts'],flush=True)
if __name__=='__main__':
 for s in sys.argv[2:] or SITES:run(s,sys.argv[1])
