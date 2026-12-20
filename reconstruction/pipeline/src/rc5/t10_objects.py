from t09_terrain import *
from sklearn.cluster import DBSCAN
from shapely.geometry import box
from shapely.affinity import rotate,translate
def axle(xy):
 xy=np.unique(xy,axis=0);check(len(xy)>4,'too few distinct points')
 c=np.median(xy,0);r=np.linalg.norm(xy-c,axis=1)
 xy=xy[r<=max(np.median(r)*4,.01)]
 V=np.linalg.svd(xy-xy.mean(0),full_matrices=False)[2]
 ang=np.arctan2(*V[0,::-1])%np.pi
 T=rot(ang);lo,hi=np.percentile(xy@T,[1,99],axis=0)
 return ((lo+hi)/2)@T.T,hi-lo,ang
def rot(a):return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
def rectangle(c,l,w,yaw):
 return translate(rotate(box(-l/2,-w/2,l/2,w/2),yaw),*c)
def vehicle_overlap(ob):
 hits=[]
 for i,a in enumerate(ob):
  for b in ob[:i]:
   if min(a['z']+a['dims'][2],b['z']+b['dims'][2])<=max(a['z'],b['z']):continue
   area=rectangle(a['center'],*a['dims'][:2],a['yaw']).intersection(rectangle(b['center'],*b['dims'][:2],b['yaw'])).area
   if area>.02:hits.append((a['id'],b['id'],area))
 return hits
def run(s,mode,batch='rc5-dev'):
 out=work(s,batch)/mode;v=np.load(out/'votes.npz');p=v['xyz'];o,shape=properties(rect(s));g=grid(p[:,:2],o);yx=tuple(g.T[::-1]);w=np.load(out/'surface.npz');d=np.load(out/'terrain.npz')
 lab=v['lab'];a=v['aux'];n=v['names'];refs=v['ref'];ar=v['aref'];ground=d['z'];src=d['src'];water=w['src']>0
 tree=cKDTree(np.argwhere(src==1)*.5+o[::-1]+.25)
 def support(xy,rad):
  dis,ids=tree.query(np.array(xy)[:,::-1],k=6)
  pts=((tree.data[ids]-o[::-1])/.5).astype(int)
  values=ground[pts[:,:,0],pts[:,:,1]]
  med=np.median(values,axis=1);med[(dis[:,-1]>rad)|(np.ptp(values,axis=1)>.6)]=np.nan
  return med
 def evidence(ids,c):
  hit=refs[ids,c-1,:].ravel()
  if c==3:hit=np.r_[hit,ar[ids,2,:].ravel()]
  ix,cnt=np.unique(hit[hit>0],return_counts=True)
  order=np.argsort(-cnt)[:8];return [str(n[ix[i]-1]) for i in order]
 obs=[];reject=[];ledger=[]
 def fail(key,why,xy,**extra):
  reject.append(dict(id=key,cause=why,center=xy,**extra))
 def group_points(sel):
  ix=np.where(sel)[0]
  if not len(ix):return []
  mask=count(g,shape,sel)>=2
  opened=nd.binary_opening(nd.binary_closing(mask,iterations=2),iterations=1)&~water
  components,num=nd.label(opened)
  cid=components[yx][ix];order=np.argsort(cid)
  uu,first,cnt=np.unique(cid[order],return_index=True,return_counts=True)
  chunks=[]
  for c,i,k in zip(uu,first,cnt):
   if not c:continue
   ids=ix[order[i:i+k]]
   if k<30:ledger.append(dict(component=int(c),n=int(k),reason='weak'));continue
   cells=np.argwhere(components==c)
   chunks.append((int(c),ids,cells))
  return chunks
 low=d['rawlow'];floor=nd.minimum_filter(np.nan_to_num(low,nan=1e5),size=25)
 for typ,prefix,c,sel in [('building','B',1,(lab==1)&(p[:,2]>floor[yx]+2)&(a!=6)&(a!=3)),('tree','T',3,((lab==3)|(a==3))&(lab!=1)&(lab!=7)&(p[:,2]>floor[yx]+1.6))]:
  for k,ids,cells in group_points(sel):
   key=prefix+str(k);pts=p[ids];xy=o+(cells[:,::-1]+.5)*.5;center=np.mean(xy,0);z=np.percentile(pts[:,2],[5,95]);top=z[1];span=np.ptp(xy,0)+.5
   if min(span)<1. or len(ids)<60:fail(key,'small cluster',center);continue
   supports=support(xy[::max(1,len(xy)//80)],6);supports=supports[np.isfinite(supports)]
   if len(supports)<3:fail(key,'no support',center,top=top);continue
   base0=float(np.median(supports))
   if top-base0<1.6:fail(key,'low relief',center);continue
   ev=evidence(ids,c);check(len(ev)>=2,'insufficient views')
   item=dict(id=key,cls=typ,n=len(ids),frames=ev,center=center,ground=base0,top=top,source='inferred',support='observed neighbourhood',extent=span,review=bool(max(span)>45 or np.ptp(supports)>1.5))
   if typ=='building':
    item.update(cells=cells,area=len(cells)*.25)
   else:
    lower=max(float(z[0]),base0+.6)
    if top-lower<.4:fail(key,'thin crown',center);continue
    item.update(crown_base=lower,density=len(cells)*.25/np.prod(span),group=bool(max(span)>9))
   obs.append(item)
 lib=P/'assets/vehicles';opts=load(lib/'library.json')['choices']
 vi=np.where((lab==7)&~water[yx])[0]
 if len(vi):
  labels=DBSCAN(eps=.45,min_samples=6).fit_predict(p[vi])
  for k in np.unique(labels[labels>=0]):
   ids=vi[labels==k];key='V'+str(k);pts=p[ids]
   if len(ids)<12:fail(key,'few points',pts[:,:2].mean(0));continue
   ctr,wh,ang=axle(pts[:,:2])
   base0=support(ctr[None],3)[0];top=np.percentile(pts[:,2],98);bot=np.percentile(pts[:,2],2)
   if not np.isfinite(base0):fail(key,'no vehicle support',ctr,span=wh);continue
   dim=np.r_[wh,top-base0]
   loss={name:np.max(abs(dim/np.array(vals['dims'])-1)) for name,vals in opts.items()};kind=min(loss,key=loss.get)
   if loss[kind]>.30:fail(key,'template not resolved',ctr,measured=dim);continue
   asset=lib/(kind+'.npz');check(sha(asset)==opts[kind]['sha256'],'template digest')
   wheels=np.load(asset)['contacts'][:,:2]@rot(ang).T+ctr
   z=support(wheels,1.75)
   if not np.isfinite(z).all():fail(key,'wheel support unknown',ctr);continue
   placed=np.median(z);err=placed-z
   item=dict(id=key,cls='vehicle',n=len(pts),frames=evidence(ids,7),center=ctr,ground=placed,z=placed,yaw=float(np.degrees(ang)),heading=None,dims=opts[kind]['span'],measured=dim,template=kind,digest=sha(asset),wheel_z=z,hover=err,raw_bottom=bot,shift=placed-bot,source='inferred',support='observed neighbourhood',review=bool(max(abs(err))>.15))
   obs.append(item)
 cars=[a for a in obs if a['cls']=='vehicle'];pairs=vehicle_overlap(cars)
 h=np.array([q for a in cars for q in a['hover']])
 result=dict(site=s,mode=mode,status='UNACCEPTED DIAGNOSTIC',objects=obs,rejected=reject,small=ledger,summary=Counter(a['cls'] for a in obs),reasons=Counter(a['cause'] for a in reject),car_pairs=pairs,hover_abs=quant(abs(h)),positive=quant(h[h>0]),negative_magnitude=quant(-h[h<0]),over_limit=(abs(h)>.15).sum(),flagged=sum(q['review'] for q in obs))
 save(out/'objects.json',result)
 print(s,result['summary'],result['flagged'],len(pairs),result['reasons'],flush=True)
if __name__=='__main__':
 for s in sys.argv[2:] or SITES:run(s,sys.argv[1])
