"""Vehicle instances from image silhouettes. One witness per camera; never synthesise a row."""
from objects import *
from shapely import affinity
def rot(y):return np.array([[np.cos(y),-np.sin(y)],[np.sin(y),np.cos(y)]])
def delta(a,b):return abs((a-b+np.pi*.5)%np.pi-np.pi*.5)
def bilinear(a,x):
 return ndi.map_coordinates(a,(np.asarray(x)*2-.5).T[::-1],order=1,mode='nearest')
def propose(s,a,fs,new):
 o,shape=properties(rect(s));dtm=a['dtm'];out=[];counter=Counter()
 for n,f in fs.items():
  R,t,C,K,w,h=f
  for j,q in enumerate(dets(s,n,'new' if new else 'legacy_masks')):
   if q['cid']!=7 or 'mask' not in q:continue
   counter['annotated']+=1;b=q['mask']
   if min(b['x'],b['y'],w-b['x']-b['w'],h-b['y']-b['h'])<1:continue
   loops=cv2.findContours(unpack(b),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
   if not loops:continue
   pts=max(loops,key=cv2.contourArea)
   if cv2.contourArea(pts)<65:continue
   uv=pts[:,0]+[b['x']+.5,b['y']+.5];z=float(np.median(dtm))+.82
   for _ in range(3):
    xy=camxy(uv,f,z)-o;mid=xy.mean(0);z=float(bilinear(dtm,mid[None])[0])+.82
   (x,y),(length,width),angle=cv2.minAreaRect(xy.astype('f'))
   if length<width:length,width,angle=width,length,angle+90
   if not (0<x<shape[1]/2 and 0<y<shape[0]/2):continue
   counter['in_roi']+=1
   cosine=(C[2]-z)/np.linalg.norm(C-np.r_[o+[x,y],z])
   fill=cv2.contourArea(xy.astype('f'))/(length*width+.001)
   if not (2.45<length<13.5 and 1.02<width<4.2 and length>1.25*width and fill>.46 and cosine>.42):continue
   score=q['score']*.4+fill*.26+cosine*.34
   out.append(dict(frame=n,idx=j,x=x,y=y,L=length,W=width,yaw=np.radians(angle%180),score=score,det=q['score'],cosine=cosine))
 return sorted(out,key=lambda v:-v['score']),counter
def clusters(boxes):
 if not boxes:return
 pts=np.array([[q['x'],q['y']] for q in boxes]);tree=cKDTree(pts);used=set()
 for i,q in enumerate(boxes):
  if i in used:continue
  ids=sorted(tree.query_ball_point(pts[i],1.18));frames=set();sel=[]
  for k in ids:
   b=boxes[k]
   if k in used or delta(b['yaw'],q['yaw'])>.52 or b['frame'] in frames:continue
   frames.add(b['frame']);sel.append(k)
  used.update(sel)
  if not sel:continue
  group=[boxes[t] for t in sel]
  angle=np.angle(sum(np.exp(2j*b['yaw'])*b['score'] for b in group))*.5
  center=np.median(pts[sel],axis=0)
  yield center,angle,group
def plane_support(a,c):
 j,i=np.floor(c*2).astype(int);y,x=np.mgrid[max(0,i-16):min(a['src'].shape[0],i+17),max(0,j-16):min(a['src'].shape[1],j+17)]
 d=np.stack([x*.5+.25-c[0],y*.5+.25-c[1]],2);r=np.linalg.norm(d,axis=2)
 ok=(a['src'][y,x]==1)&(r>=2.4)&(r<=8)
 if ok.sum()<10:return None
 A=np.c_[d[ok],np.ones(ok.sum())];Z=a['h'][y[ok],x[ok]]
 use=np.ones(len(A),bool)
 for _ in range(3):
  if use.sum()<8:return None
  fit=np.linalg.lstsq(A[use],Z[use],rcond=None)[0];use=abs(A@fit-Z)<.23
 if np.linalg.norm(fit[:2])>.23:return None
 phi=np.arctan2(A[use,1],A[use,0]);gap=np.diff(np.r_[np.sort(phi),phi.min()+2*np.pi]).max()
 return fit,bool(gap<np.pi and use.sum()>=24),int(use.sum())
def run(s):
 out=folder(s);d,a,m=data(s);root,mp,_,dp,fs=geo(s);o,shape=properties(rect(s));new=(out/'evidence.npz').exists()
 boxes,cnt=propose(s,a,fs,new);save(out/'silhouettes.json',boxes)
 built=np.load(out/'built.npy');lib=P/'assets/vehicles';opts=load(lib/'library.json')['choices'];choices=[];reject=Counter()
 for ctr,yaw,group in clusters(boxes):
  i,j=np.floor(ctr[::-1]*2).astype(int)
  if a['w'][i,j] or a['src'][i,j]==0 or built[i,j]:reject['outside']+=1;continue
  p=plane_support(a,ctr)
  z0=float(a['dtm'][i,j])
  if p is None:fit=np.array([0.,0.,z0]);support=False;ns=0
  else:fit,support,ns=p
  vals=np.array([[b['L'],b['W']] for b in group]);l,w=np.percentile(vals,32,axis=0)
  center=ctr
  sl=np.s_[max(0,i-7):min(i+8,shape[0]),max(0,j-7):min(j+8,shape[1])]
  y,x=np.mgrid[sl];rel=(np.stack([x*.5+.25,y*.5+.25],2)-ctr)@rot(yaw)
  mid=(abs(rel[:,:,0])<l*.44)&(abs(rel[:,:,1])<min(1.,w*.43))
  z=a['z'][sl][mid]-fit[2];z=z[np.isfinite(z)]
  rise=float(np.percentile(z,80)) if len(z)>2 else 0.
  raised=int(((z>.54)&(z<3.65)).sum())
  valid=(raised>=5 and .65<rise<3.65)
  gl=len(group);det=max(q['det'] for q in group)
  if len(z)>=10 and raised/len(z)<.16:reject['clear_or_unsupported']+=1;continue
  if not valid and gl<2:reject['single_weak']+=1;continue
  if gl==1 and not (det>.58 and group[0]['cosine']>.78 and raised>=8):status='candidate'
  elif gl>=2 or valid:status='review'
  else:status='candidate'
  dims=np.array([l,max(1.32,w-.22),rise if valid else 1.65])
  loss={k:float(np.linalg.norm((np.array(q['dims'])-dims)/dims*[1.3,.75,.75])) for k,q in opts.items()}
  kind=min(loss,key=loss.get);D=opts[kind]['dims']
  if loss[kind]>.60 or (l>6.6 and not valid):status='candidate'
  if abs(z0-fit[2])>.72:status='candidate'
  if np.linalg.norm(fit[:2])>.16:fit[:2]*=.16/np.linalg.norm(fit[:2])
  vec=rot(yaw)[:,0];xaxis=np.r_[vec,vec@fit[:2]];xaxis/=np.linalg.norm(xaxis)
  zaxis=np.r_[-fit[:2],1.];zaxis/=np.linalg.norm(zaxis)
  R=np.stack([xaxis,np.cross(zaxis,xaxis),zaxis],axis=1)
  wheels=np.load(lib/(kind+'.npz'))['contacts']@R.T+np.r_[ctr,fit[2]]
  xy=wheels[:,:2];ids=np.floor(xy*2).astype(int)
  if (ids<0).any() or (ids>=np.array(shape[::-1])).any():reject['boundary']+=1;continue
  ground=bilinear(a['dtm'],xy);dh=wheels[:,2]-ground;adjust=np.clip(-np.median(dh),-.12,.12)
  wheels[:,2]+=adjust;dh+=adjust
  codes=a['src'][tuple(ids.T[::-1])];ph=not np.isin(codes,[1,2]).all()
  # Independent-looking views are only a consistency diagnostic, never external truth.
  checks=[]
  for bb in group[:8]:
   n=bb['frame'];f=fs[n];uv,z,ok=project(wheels+np.r_[o,0],f);D=depth(dp/(n+'.geometric.bin'))
   u,v=np.int32(uv[ok]).T;dep=D[v,u];err=dep-z[ok];checks.append([n,int(((dep>0)&(abs(err)<.2)).sum())])
  if status!='candidate' and support and valid and not ph and np.max(abs(dh))<=.15 and sum(q[1]>=1 for q in checks)>=2 and np.max(np.abs(dims/np.array(opts[kind]["dims"])-1))<=.15:status='main'
  reasons=[]
  if ph:reasons.append('temporary support')
  if max(abs(dh))>.15:reasons.append('wheel height')
  if not support:reasons.append('road not bracketed')
  if status!='main':reasons.append('type or contact unverified')
  poly=sh.Polygon(np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*np.array(opts[kind]['span'][:2])*.5@rot(yaw).T+ctr)
  if (raster(poly,shape)&(built|(a['w']>0))).any():reject['collision']+=1;continue
  q=dict(cls='vehicle',center=ctr,bottom=fit[2]+adjust,top=fit[2]+adjust+opts[kind]['dims'][2],R=R,yaw=np.degrees(yaw),template=kind,measured=dims,status=status,review=reasons,frames=[b['frame'] for b in group],views=gl,checks=checks,support=ns,raised=raised,wheel_source=codes,residual=dh,score=det)
  choices.append((q,poly))
 obs=[];polys=[]
 for q,poly in sorted(choices,key=lambda q:(q[0]['status']=='candidate',-q[0]['views'],-q[0]['raised'],-q[0]['score'])):
  if any(p.intersects(poly) and p.intersection(poly).area>.02 for p in polys):reject['overlap']+=1;continue
  q['id']='V%03d'%(len(obs)+1);obs.append(q);polys.append(poly)
 img0=np.asarray(Image.open(out/'entities.png'))[::-1].copy()
 for q,poly in zip(obs,polys):cv2.polylines(img0,[np.rint(np.array(poly.exterior.coords)*2).astype('i')],True,(255,213,45) if q['status']!='candidate' else (201,80,220),1)
 img(out/'instances.png',img0);save(out/'vehicles.json',obs);save(out/'vehicle_audit.json',dict(new=new,counts=cnt,proposals=len(boxes),reject=reject,objects=len(obs),status=Counter(q['status'] for q in obs)))
 print(s,load(out/'vehicle_audit.json'))
if __name__=='__main__':
 for s in sys.argv[1:] or sites:run(s)
