"""Choose small, auditable rigid placement refinements. Never edit terrain or promote confidence."""
from seat import *
def eval_height(a,z,xy):
 H,W=a['src'].shape
 x,y=(xy*2).transpose(2,0,1);i=np.floor(y).astype(int);j=np.floor(x).astype(int)
 valid=(i>=0)&(i<H)&(j>=0)&(j<W);i=i.clip(0,H-1);j=j.clip(0,W-1)
 u=x-j;v=y-i
 Z=z[i,j];X=z[i,j+1];Y=z[i+1,j];Q=z[i+1,j+1]
 # Evaluate both quad diagonals. Minimise worst residual without assuming a triangulation.
 h=Z+u*(X-Z)+v*(Y-Z);diff=Q-X-Y+Z
 lo=h+np.minimum(u,v)*diff;hi=h+np.maximum(u+v-1,0)*diff
 ok=valid&(a['src'][i,j]>0)
 return lo,hi,ok.all(1)
def run(s):
 out=folder(s);a=dict(np.load(out/'land.npz'));z=corners(a);inv=load(out/'vehicles.json');lib=P/'assets/vehicles';opts=load(lib/'library.json')['choices']
 built=np.load(out/'built.npy');report=[]
 def fp(c,Q,kind):return sh.Polygon(np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*np.array(opts[kind]['span'][:2])*.5@Q[:2,:2].T+c)
 polys=[fp(q['center'],np.array(q['R']),q['template']) for q in inv]
 for idx,q in enumerate(inv):
  if q['status']=='candidate':continue
  kind=q['template'];pts=np.load(lib/(kind+'.npz'))['contacts'];p0=np.array(q['center']);Q0=np.array(q['R']);p1=pts@Q0.T+np.r_[p0,q['bottom']]
  u,v,ok=eval_height(a,z,p1[None,:,:2]);prior=float(np.max(abs(np.stack([u,v])-p1[:,2])))
  if prior<.12 or not ok[0]:continue
  offsets=np.array([[x,y] for x in np.arange(-6,7) for y in np.arange(-6,7) if x*x+y*y<=36])*.04
  D=np.tile(offsets,(5,1));t=np.radians(q['yaw']+np.repeat([0.,2.,-2.,4.,-4.],len(offsets)))
  U=np.stack([np.cos(t),np.sin(t)],axis=1);V=np.stack([-np.sin(t),np.cos(t)],axis=1)
  A=pts[None,:,0,None]*U[:,None,:]+pts[None,:,1,None]*V[:,None,:]
  xy=p0+D;left,right,ok=eval_height(a,z,xy[:,None]+A)
  M=np.concatenate([A,np.ones((*A.shape[:2],1))],axis=2)
  abc=np.einsum('ijk,ik->ij',np.linalg.pinv(M),(left+right)*.5)
  slope=abc[:,:2];slope*=np.minimum(1,.17/np.maximum(np.linalg.norm(slope,axis=1,keepdims=True),.001))
  X=np.c_[U,np.sum(U*slope,axis=1)];X/=np.linalg.norm(X,axis=1,keepdims=True)
  Z=np.c_[-slope,np.ones(len(U))];Z/=np.linalg.norm(Z,axis=1,keepdims=True)
  Q=np.stack([X,np.cross(Z,X),Z],axis=2)
  pts1=pts[None]@Q.transpose(0,2,1)
  target=xy[:,None]+pts1[:,:,:2]
  h1,h2,ok=eval_height(a,z,target)
  diff=pts1[:,:,2]-np.stack([h1,h2])
  minimum=diff.min(axis=(0,2));maximum=diff.max(axis=(0,2));dh=(maximum-minimum)*.5
  base=-(maximum+minimum)*.5
  score=dh+np.linalg.norm(D,axis=1)*.135+abs(t-np.radians(q['yaw']))*.24
  for k in np.argsort(score):
   if score[k]>=prior:break
   if not ok[k] or abs(base[k]-q['bottom'])>.25:continue
   poly=fp(xy[k],Q[k],kind)
   if any(j!=idx and p.intersects(poly) and p.intersection(poly).area>.02 for j,p in enumerate(polys)):continue
   if (raster(poly,built.shape)&(built|(a['w']>0))).any():continue
   report.append(dict(id=q['id'],delta=D[k],pre=prior,post=dh[k],angle=np.degrees(t[k])-q['yaw']))
   polys[idx]=poly;q['top']+=base[k]-q['bottom'];q['bottom']=base[k];q['R']=Q[k];q['center']=xy[k];q['yaw']=np.degrees(t[k]);q['residual']=pts1[k,:,2]+base[k]-contact(z,target[k])
   q['wheel_source']=a['src'][tuple(np.floor(2*target[k]).astype(int).T[::-1])]
   if dh[k]<=.15:q['review']=[u for u in q['review'] if u!='wheel height']
   if not np.isin(q['wheel_source'],[1,2]).all() and q['status']=='main':
    q['status']='review';q['review'].append('temporary support')
   break
 save(out/'rigid.json',report);save(out/'vehicles.json',inv);print(s,len(report),[(q['id'],round(float(q['post']),3)) for q in report if q['post']>.14])
if __name__=='__main__':
 for s in sys.argv[1:] or sites:run(s)
