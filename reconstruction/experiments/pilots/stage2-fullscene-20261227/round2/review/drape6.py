"""Retriangulate the continuous dry class interfaces, keeping D5 planes. No water/step moves.
Per corner, intersect the quadratic with every incident original ray in XY. Share each new
edge intersection on all incident faces. Geometry is re-cut, not recolored by a shader.
This is a separate release-blocked experiment, not an edit to any frozen scene.
"""
from core import *
from collections import Counter,defaultdict
import math,ctypes as ct,shapely as sh,sys,time
from scipy import ndimage

def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def mark(v,f,m,shape,org):
 mask=np.zeros(shape,'i4');x,y=org[:2];fn=ct.CDLL('review/cover6.so').cover;fn.restype=None;args=[np.ascontiguousarray(a,dtype=b)for a,b in zip([v,f,m],['f8','i4','u1'])];fn(shape[1],shape[0],ct.c_double(x),ct.c_double(y),len(f),*[ct.c_void_p(a.ctypes.data)for a in args+[mask]]);return mask

def edges(v,f,m):
 n=len(v);r=f.ravel().astype('i8');c=np.roll(f,-1,axis=1).ravel().astype('i8');e=np.minimum(r,c)*n+np.maximum(r,c);ii=e.argsort();z=e[ii];i=np.flatnonzero(z[1:]==z[:-1]);a=ii[i];b=ii[i+1];over=int(np.count_nonzero(z[:-2]==z[2:]));req(not over and np.all((r[a]==c[b])&(r[b]==c[a])),'nonmanifold or reversed');wall=np.ones(len(e),bool);wall[a]=False;wall[b]=False
 border=set((r[wall]*n+c[wall]).tolist());boundary={(i//n,i%n)for i in border};diff=m[a//3]!=m[b//3];k=a[diff];j=b[diff];s=np.c_[r[k],c[k],k//3,j//3];return boundary,s,over

def turns(v,seg):
 x,y=seg[:,:2].T;ii=np.r_[x,y];jj=np.r_[y,x];counts=np.bincount(ii,minlength=len(v));q=counts[ii]==2;order=np.argsort(ii[q]);p=ii[q][order][::2];a,b=jj[q][order].reshape(-1,2).T;u=v[a,:2]-v[p,:2];w=v[b,:2]-v[p,:2];phi=np.arctan2(abs(u[:,0]*w[:,1]-u[:,1]*w[:,0]),-(u*w).sum(1));return p,phi

def run(s,out):
 t0=time.monotonic();src=Path('ground_d/out',s);d=Path(out,s);req(not d.exists(),'not fresh');data=np.load(src/'Terrain.npz');k=np.load(src/'review.npz');V=data['v'];F=data['f'];m=data['mat'];ev=data['evidence'];groups=data['groups'];xy=V[:,:2];n=len(V);p=V[F];nor=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);top=nor[:,2]>0;water=m==6;dont=~top|water;lp=k['locked'];pr=k['parent_triangle']//2;lock=(top&(pr<lp.size));lock[lock]=lp.ravel()[pr[lock]];block=dont|lock;gb,sem,over=edges(V,F,m);skip=np.zeros(n,bool);skip[F[block].ravel()]=True;skip[np.array(list(gb)).ravel()]=True
 nodes,ang=turns(V,sem);good=nodes[~skip[nodes]&(ang>math.radians(12))];isnode=np.zeros(n,bool);isnode[good]=True;st=defaultdict(dict);links=defaultdict(list);stats=Counter()
 for x,y,u,w in sem.tolist():
  if isnode[x]:links[x].append(y)
  if isnode[y]:links[y].append(x)
 for j in range(3):
  for i in np.flatnonzero(isnode[F[:,j]]):
   x,a,b=np.roll(F[i],-j).tolist();st[x][a]=(b,i)
 pos=list(V);corner={};pie={};rebuild=set();touched=[];strength={};norm=lambda x:math.sqrt(x.dot(x));small=1.e-6
 for i in good:
  x=int(i);a,b=links[x];u=xy[a]-xy[x];w=xy[b]-xy[x]
  if cross(u,w)<0:a,b=b,a;u,w=w,u
  if cross(u,w)<small:stats['parallel']+=1;continue
  U=u*min(.455,.229/norm(u));W=w*min(.455,.229/norm(w));j=a;path=[];frac=[];ts=[];idx=[];ok=True;mini=1.
  while True:
   R=xy[j]-xy[x];aa=math.sqrt(max(0.,cross(U,R)));bb=math.sqrt(max(0.,cross(R,W)));t=aa/(aa+bb);off=(1-t)**2*U+t*t*W;lam=off.dot(R)/R.dot(R);mini=min(mini,.455/lam) if lam>0 else 0.;path.append(j);ts.append(t);frac.append(lam)
   if j==b:break
   if j not in st[x]or len(path)>len(st[x]):ok=False;break
   j,face=st[x][j];idx.append(face)
  if not ok or mini<.1 or min(np.diff(ts),default=0)<.003:stats['small_angle']+=1;continue
  right=m[st[x][b][1]];left=m[idx[0]];req(left!=right and all(m[q]==left for q in idx),'class not uniform at turn');U*=mini;W*=mini
  def z(t,face):
   pt=(1-t)**2*U+t*t*W;N=nor[face];return np.r_[xy[x]+pt,V[x,2]-(N[:2]@pt)/N[2]]
  # Exact quadratic midpoint-to-chord XY error = ||U + W|| * interval^2/4; share ray cuts, avoid redundant arc samples.
  fan=[];arc=[];smallest=10.
  for t,j,dlt in zip(ts,path,frac):fan.append(V[x]+(V[j]-V[x])*(dlt*mini))
  for h,face in enumerate(idx):
   ta,tb=ts[h:h+2];ndiv=max(1,int(math.ceil((tb-ta)*math.sqrt(norm(U+W)/(.02*4)))));cur=[fan[h]]+[z(ta+(tb-ta)*k/ndiv,face)for k in range(1,ndiv)]+[fan[h+1]];arc.append(cur);sz=[cross(u[:2]-xy[x],w[:2]-xy[x])for u,w in zip(cur,cur[1:])];smallest=min(smallest,min(sz))
  if smallest<2.e-5:stats['sliver_guard']+=1;continue
  touched.append(x)
  for j,pnt in zip(path,fan):corner[(x,j)]=len(pos);pos.append(pnt)
  for h,face in enumerate(idx):
   mid=[]
   for t in arc[h][1:-1]:mid.append(len(pos));pos.append(t)
   ring=[corner[(x,path[h])]]+mid+[corner[(x,path[h+1])]];pie[(face,x)]=(ring,right)
  rebuild.update(q[1]for q in st[x].values())
 print('stars',s,len(good),len(touched),len(rebuild),stats,round(time.monotonic()-t0,1),flush=True);v=np.array(pos);chg=np.array(sorted(rebuild));req(not block[chg].any(),'protected face touched');ff=[];pa=[];mat=[];reb=np.zeros(len(F),bool);reb[chg]=True
 for face in chg:
  ring=[];tri=F[face].tolist()
  for j,x in enumerate(tri):
   prev=tri[j-1];nxt=tri[(j+1)%3];token=(face,x)
   if token in pie:
    curve,other=pie[token];ring.extend(curve[::-1]);
    for a,b in zip(curve,curve[1:]):ff.append((x,a,b));pa.append(face);mat.append(other)
   else:
    if (x,prev)in corner:ring.append(corner[(x,prev)])
    ring.append(x)
    if (x,nxt)in corner:ring.append(corner[(x,nxt)])
  if len(ring)==3:ff.append(ring);pa.append(face);mat.append(m[face]);continue
  loc=v[ring,:2];poly=sh.Polygon(loc);req(poly.is_valid,'invalid remaining polygon');ix={tuple(pt):q for pt,q in zip(loc,ring)};cdt=sh.constrained_delaunay_triangles(poly);req(len(cdt.geoms)==len(ring)-2,'CDT coverage');
  for t in cdt.geoms:
   q=[ix[tuple(pt)] for pt in sh.get_coordinates(t)[:-1]];a,b,c=v[q,:2];ff.append(q if cross(b-a,c-a)>0 else q[::-1]);pa.append(face);mat.append(m[face])
 f=np.vstack([F[~reb],np.asarray(ff,'i4')]);par=np.r_[np.flatnonzero(~reb),pa].astype('i4');mc=np.r_[m[~reb],np.asarray(mat,'u1')];isnew=m[par]!=mc;ev2=ev[par].copy();ev2[isnew]=1;g2=groups[par].copy();xyz=v[f];N=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]);polyarea=np.bincount(par,weights=N[:,2]/2,minlength=len(m));areas=np.abs(polyarea-nor[:,2]/2);plane=nor[par]/np.linalg.norm(nor[par],axis=1)[:,None];dz=np.einsum('ijk,ik->ij',xyz-p[par,:1,:],plane);req(np.max(abs(dz))<1.e-7 and areas.max()<1.e-8,'not derived from D5 triangle planes');
 # Revalidate actual float32 display and RT precision, retaining all split indices.
 rounded=v.astype('f4').astype('f8');mpts=rounded[f];N2=np.cross(mpts[:,1]-mpts[:,0],mpts[:,2]-mpts[:,0]);side,seg,of=edges(rounded,f,mc);nodes2,phi=turns(rounded,seg);height=np.einsum('ijk,ik->ij',mpts-p[par,:1,:],plane);old=mark(V,F,m,lp.shape,k['bounds']);after=mark(rounded,f,mc,lp.shape,k['bounds']);expected=1<<k['after'].astype('i4');req(np.array_equal(old,expected),'D5 class mismatch');print('verify',s,len(f),round(time.monotonic()-t0,2),flush=True);vis={}
 for a in load('private/clean5/registry.json'):
  if a['site']!=s:continue
  def which(coords):
   q=(coords-a['C'])@(np.array(a['K'])@a['R']).T;xy=q[:,:2]/np.maximum(q[:,2:],.1);return (xy>=0).all(1)&(xy<a['size']).all(1)&(q[:,2]>0)
  fixed=which(V[nodes]);new=which(rounded[nodes2]);vis[a['key']]=dict(treated=int(sum(which(V[touched]))),energy_before=float((ang[fixed]**2).sum()),energy_after=float((phi[new]**2).sum()),sharp_before=int(sum(ang[fixed]>=math.radians(75))),sharp_after=int(sum(phi[new]>=math.radians(75))),pose_hash=a['pose_hash'])
 rep=dict(site=s,source=sha(src/'Terrain.npz'),method=sha(__file__),kernel=sha('review/cover6.so'),old_faces=len(m),new_faces=len(f),cut=len(touched),protected=int(np.count_nonzero(skip[nodes])),tested=len(good),unmoved=stats,old_kink_energy=float(ang@ang),new_kink_energy=float(phi@phi),old_sharp=int((ang>=math.radians(75)).sum()),new_sharp=int((phi>=math.radians(75)).sum()),boundary_change=len(side^gb),bad_top=int(np.sum((N2[:,2]<=0)&top[par])),locked_split=int(lock[chg].sum()),water_step_split=int(dont[chg].sum()),max_plane_m=float(np.max(abs(height))),uncovered=int((after==0).sum()),wrong_class=int(np.count_nonzero(after!=expected)),changed_centres=int(np.count_nonzero(old!=after)),overfull=of,changed_area=float(N[isnew,2].sum()/2),changed_faces=int(isnew.sum()),overlap_m2=float(areas.sum()),views=vis,scope='Separate dry-only CDT subproblem. No edits of D5. Vector curvature metric is sampling-sensitive. No claims about true semantics, occlusion, or RF.')
 d.mkdir(parents=True);np.savez_compressed(d/'Terrain.npz',header=data['header'],v=v,f=f,mat=mc,evidence=ev2,groups=g2,parent=par,transform=data['transform']);rep['mesh']=sha(d/'Terrain.npz');save(d/'stats.json',rep);print(s,rep['old_sharp'],rep['new_sharp'],rep['changed_centres'],rep['bad_top'],vis,flush=True)
if __name__=='__main__':
 for s in sys.argv[2:]:run(s,sys.argv[1])
