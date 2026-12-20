"""Bounded visual road interpolation and rigid chassis fit. No upgrade of contact status."""
from cars import *
def corners(a):
 def calc(mask):
  def p(x):
   t=np.pad(x,1);return t[1:,1:]+t[1:,:-1]+t[:-1,1:]+t[:-1,:-1]
  return p(np.where(mask,a['h'],0)),p(mask.astype(float))
 n,d=calc(np.isin(a['src'],[1,2,3]));x,y=calc(a['src']>0)
 return np.where(d>0,n/np.maximum(1,d),x/np.maximum(1,y))
def contact(height,xy):
 a=xy*2;X,Y=np.floor(a).astype('i').T;u,v=(a-np.floor(a)).T
 # Bilinear quad height for fitting. Actual output triangle test runs after export.
 return height[Y,X]*(1-u)*(1-v)+height[Y,X+1]*u*(1-v)+height[Y+1,X]*v*(1-u)+height[Y+1,X+1]*u*v
def run(s):
 out=folder(s);a=dict(np.load(out/'land.npz'));inv=load(out/'vehicles.json');lib=P/'assets/vehicles';opts=load(lib/'library.json')['choices']
 h=a['h'];original=h.copy();obs=a['src']!=4
 built=np.load(out/'built.npy')
 accum=np.zeros_like(h);weight=accum.copy();before=[]
 for q in inv:
  if q['status']=='candidate':continue
  ctr=np.array(q['center']);before.extend(np.abs(q['residual']))
  plane=plane_support(a,ctr)
  if not plane or not plane[1]:continue
  fit=plane[0];L,W,_=opts[q['template']]['dims'];r=np.radians(q['yaw'])
  j,i=np.floor(ctr*2).astype(int);b=int(max(10,L+4))
  y,x=np.mgrid[max(0,i-b):min(h.shape[0],i+b+1),max(0,j-b):min(h.shape[1],j+b+1)]
  delta=np.stack([x*.5+.25,y*.5+.25],2)-ctr
  dx,dy=np.abs(delta@rot(r)).transpose(2,0,1)
  w=np.clip(np.minimum(L*.5+1.1-dx,W*.5+1.1-dy),0,1)
  target=delta@fit[:2]+fit[2]
  m=(a['src'][y,x]==4)&~built[y,x]&(abs(target-h[y,x])<.85)
  ii=y[m],x[m];accum[ii]+=w[m]*target[m];weight[ii]+=w[m]
 good=weight>0;res=accum[good]/weight[good]
 h[good]=h[good]+np.minimum(weight[good],1)*(res-h[good])
 cap=a['cap'];bound=(a['src']==4)&np.isfinite(cap)
 h[bound]=np.minimum(h[bound],cap[bound]+.3)
 a['cls'][weight>.5]=2
 check(np.array_equal(original[obs],h[obs],equal_nan=True),'measured changed')
 a['dtm']=extend(h);z=corners(a);after=[]
 for q in inv:
  model=np.load(lib/(q['template']+'.npz'));pts=model['contacts'];ctr=np.array(q['center'])
  center=np.r_[ctr,q['bottom']];ori=np.asarray(q['R'])
  wheels=pts@ori.T+center;road=contact(z,wheels[:,:2])
  transform=np.c_[wheels[:,:2]-ctr,np.ones(len(wheels))]
  fit=np.linalg.lstsq(transform,road,rcond=None)[0]
  if np.linalg.norm(fit[:2])>.15:fit[:2]*=.15/np.linalg.norm(fit[:2])
  v=rot(np.radians(q['yaw']))[:,0];x=np.r_[v,v@fit[:2]];x/=np.linalg.norm(x)
  t=np.r_[-fit[:2],1.];t/=np.linalg.norm(t);R=np.stack([x,np.cross(t,x),t],1)
  w=pts@R.T+np.r_[ctr,fit[2]]
  if (w[:,:2]<0).any() or (w[:,:2]*2>=h.shape[::-1]).any():R=ori;w=wheels;fit[2]=center[2]
  road=contact(z,w[:,:2]);err=w[:,2]-road
  val=fit[2]-(err.max()+err.min())*.5
  val=np.clip(val,center[2]-.33,center[2]+.33)
  q['pre_residual']=q['residual'];q['residual']=err+val-fit[2];q['top']+=val-q['bottom'];q['bottom']=val;q['R']=R
  q['review']=[r for r in q['review'] if r!='wheel height']
  if max(abs(q['residual']))>.15:
   q['review'].append('wheel height')
   if q['status']=='main':q['status']='review'
  if q['status']!='candidate':after.extend(abs(q['residual']))
 trees=load(out/'trees.json')
 for q in trees:
  x=np.array(q['center'])
  if a['src'][tuple((2*x).astype(int)[::-1])]==0:continue
  bottom=float(contact(z,x[None])[0])
  if bottom<q['top']-.65:
   q['bottom']=bottom
   q['lower']=max(bottom+.1,q['lower'])
 save(out/'trees.json',trees)
 save(out/'vehicles.json',inv);np.savez_compressed(out/'land.npz',**a)
 save(out/'chassis.json',dict(before=quant(before),after=quant(after),over=int((np.array(after)>.15).sum()),ph_cells=good.sum(),observed_delta=0))
 print(s,load(out/'chassis.json'))
if __name__=='__main__':
 for s in sys.argv[1:] or sites:run(s)
