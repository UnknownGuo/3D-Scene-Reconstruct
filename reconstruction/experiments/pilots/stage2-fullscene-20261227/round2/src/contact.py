"""Cold PLY cross-check, no reliance on proposed terrain samples. Immutable support roster incl. two-ended tracks."""
from core import *
import sys,shapely as sh
from rtmodel import FACETS,readmesh,digest
os.environ['E']=str(P/'objects');sys.path.insert(0,os.environ['E']);from mesh import gap,template
from cars import track_gaps
from scipy.spatial import cKDTree
class Terrain:
 def __init__(self,rt,meta):
  v,f=readmesh(rt/meta['file']);req(digest(v)==meta['xyz_sha256']and digest(f)==meta['tri_sha256'],'terrain changed');self.tri=v[f];self.grid=[]
  for i in range(0,len(f),300000):
   t=self.tri[i:i+300000,:,:2].astype(float);lo=t.min(1);hi=t.max(1);ctr=(lo+hi)*.5;L=np.max(hi-lo,axis=1);ex=np.ceil(np.log2(np.maximum(.125,L))).astype(int)
   for a in np.unique(ex):
    ix=np.flatnonzero(ex==a);self.grid.append((2.**(a-1),cKDTree(ctr[ix]),ix+i))
 def points(self,Q):
  if len(Q)==0:return np.empty(0)
  answer=np.full(len(Q),-np.inf)
  for dist,tree,ids in self.grid:
   results=tree.query_ball_point(Q,dist+1.e-6,p=np.inf);count=np.array(list(map(len,results)));idx=count.nonzero()[0]
   if not len(idx):continue
   rows=np.repeat(idx,count[idx]);tr=self.tri[ids[np.concatenate(results[idx])]].astype(float);O=tr[:,0];U=tr[:,1]-O;V=tr[:,2]-O;D=Q[rows]-O[:,:2];cross=lambda u,v:u[:,0]*v[:,1]-u[:,1]*v[:,0];det=cross(U,V);i=det>1.e-10;det[~i]=1.;s=cross(D,V)/det;t=cross(U,D)/det;valid=i&(s>=-1.e-7)&(t>=-1.e-7)&(s+t<=1.0000001);h=O[:,2]+U[:,2]*s+V[:,2]*t;np.maximum.at(answer,rows[valid],h[valid])
  return answer
 def local(self,tri):
  p=tri.reshape(-1,3)[:,:2];lo=p.min(0);hi=p.max(0);mid=.5*(hi+lo);radius=.5*max(hi-lo);ix=[]
  for span,tree,inds in self.grid:ix.extend(inds[tree.query_ball_point(mid,radius+span+1.e-6,p=np.inf)])
  possible=self.tri[np.asarray(ix,dtype=int)].astype(float);sel=((possible[:,:,:2].max(1)>=lo)&(possible[:,:,:2].min(1)<=hi)).all(1);g=possible[sel];return float(gap(tri,g))if len(g)else float('inf')

def verify(rt,dst):
 meta=load(rt/'manifest.json');site=meta['site'];src=Path('../integrated')/site/'rt';m=load(src/'manifest.json');frozen={o['id']:o for o in m['objects']};bank=np.memmap(src/'faces.bin',dtype=FACETS,mode='r');obs={o['id']:o for o in meta['objects']};plan=P/f'objects/runs/final4h/qa/{site}_cars.json';ref=load(plan)['cars'];H=Terrain(rt,meta['terrain']);results={};fail=[];missing=[];warn=[];A=np.array([v['contacts']for v in ref.values()]).reshape(-1,3);heights=H.points(A[:,:2]).reshape(-1,4);seen=set()
 for (k,car),h in zip(ref.items(),heights,strict=True):
  ids=car['ids'];seen.update(ids);contacts=np.array(car['contacts']);parts=[];T=np.array(car['transform']);tilt=T[:,:3,:3].copy();tilt/=np.linalg.norm(tilt,axis=1)[:,None,:];pitch=np.degrees(np.arctan2(-tilt[:,2,0],np.hypot(tilt[:,0,0],tilt[:,1,0])));roll=np.degrees(np.arctan2(tilt[:,2,1],tilt[:,2,2]));angle=float(max(abs(roll).max(),abs(pitch).max()))
  for uid in ids:
   row=obs[uid];v,f=readmesh(rt/row['mesh']);req(digest(v)==frozen[uid]['xyz_sha256']and digest(f)==frozen[uid]['tri_sha256'],'changed vehicle '+uid);parts.append((v,f))
  clearance=[H.local(v[f]) for v,f in parts];values=clearance[1:]
  if car['kind']=='tracked':
   values=[]
   for (v,f),trans,(actual,ff) in zip(template('tracked')[1:],T[1:],parts[1:],strict=True):
    req(abs(v@trans[:3,:3].T+trans[:3,3]-actual).max()<.0008,'track pose');values.extend(track_gaps(trans,v,H).tolist())
  delta=contacts[:,2]-h;joined=np.r_[delta,values,clearance[1:]];req(len(delta)==len(values)==4,'support count')
  if not np.isfinite(joined).all()or max(abs(joined))>1.e6:missing.append(k);results[k]=dict(missing=True);continue
  lo=float(joined.min());hi=float(joined.max());record=dict(nominal=delta,footprint=values,whole=clearance[1:],body=clearance[0],min=lo,max=hi,tilt=angle,nominal_shift_m=float(np.max(abs(delta-car['nominal_gap_m']))),sweep_delta_m=float(np.max(abs(np.asarray(values)-car['gap_m']))))
  if lo<-.05 or hi>.15 or angle>10 or clearance[0]<-.05:fail.append(k)
  elif hi>.06:warn.append(k)
  results[k]=record
 req(seen=={x['id']for x in meta['objects']if x['kind']=='vehicle'},'changed vehicle denominator')
 # Only the actual base-wall perimeter, not internal triangulation. Add regular 10 cm stations including endpoints.
 samples=[];ids=[]
 for o in m['objects']:
  if o['kind']!='building':continue
  v,f=readmesh(src/o['mesh']);t=bank[o['face_start']:o['face_start']+len(f)];face=f[t['role']==m['roles'].index('base')];edges=np.sort(np.vstack([face[:,[0,1]],face[:,[1,2]],face[:,[2,0]]]),axis=1);u,n=np.unique(edges,axis=0,return_counts=True);border=u[n==1];req(len(border)>0,'no perimeter '+o['id']);
  for a,b in v[border].astype('f8'):
   size=max(1,int(np.ceil(np.linalg.norm((b-a)[:2])/.1)));samples.append(np.linspace(a,b,size+1));ids.extend([o['id']]*(size+1))
 B=np.vstack(samples)if samples else np.empty((0,3));xyz=B[:,:2];Z=np.concatenate([H.points(xyz[k:k+15000]) for k in range(0,len(B),15000)])if len(B)else np.empty(0);dz=B[:,2]-Z;ok=np.isfinite(dz);idx=np.flatnonzero(ok&(dz>0));top=idx[np.argsort(-dz[idx])[:25]];walls=dict(no_data=int((~ok).sum()),n=len(B),positive=len(idx),max_gap=float(dz[ok].max(initial=0)),over5mm=int((dz[ok]>.005).sum()),over5cm=int((dz[ok]>.05).sum()),signed=total(dz[ok]),positive_ids=sorted({ids[i]for i in idx}),largest=[dict(id=ids[i],xyz=B[i],gap=float(dz[i])) for i in top]);dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'wall_contacts.npz',id=np.asarray(ids),base=B,gap=dz)
 out=dict(site=site,rt_sha=sha(rt/'manifest.json'),car_sha=sha(plan),cars=results,supports=len(A),failures=fail,missing=missing,warnings=warn,walls=walls);save(dst/'contact.json',out);print(site,len(A),'missing',len(missing),'hard',len(fail),'warn',len(warn),'wall gaps',len(idx),walls['over5mm'],walls['over5cm'],walls['max_gap'],walls['no_data'],flush=True)
if __name__=='__main__':verify(Path(sys.argv[1]),Path(sys.argv[2]))
