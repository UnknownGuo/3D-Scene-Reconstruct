from core import *
from pathlib import Path
from rtmodel import readmesh,FACETS,digest
from functools import lru_cache
import numpy as np,ctypes,trimesh,sys,math
from scipy.spatial import cKDTree
from collections import Counter,defaultdict
X=Path(__file__).resolve().parents[1];D=X/'review11';H=X/'checks/intersect8.so';f=ctypes.CDLL(str(H)).clash;f.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_int];f.restype=ctypes.c_int

def collide(a,b,segment=False):
 a=np.ascontiguousarray(a,'d');b=np.ascontiguousarray(b,'d')
 if len(a)==0 or len(b)==0:raise ValueError('empty mesh')
 assert (a.shape==(2,3) if segment else a.shape[1:]==(3,3))and b.shape[1:]==(3,3)
 h=f(a.ctypes.data,0 if segment else len(a),b.ctypes.data,len(b));assert h in [0,1];return bool(h)

from itertools import product
R=X/'stemstudy12';ref=R/'direct.json';rows=load(ref)['rows'];scene='a_full';m0=R/'display'/(scene+'.npz');z=np.load(m0);r=X/'native11'/scene/'rt';m=load(r/'manifest.json');obs={u['id']:u for u in m['objects']if u['kind']!='terrain'};box={k:np.array(o['bbox_m'])for k,o in obs.items()};records={};payload={};frozen=X/'review11'/(scene+'-physical.json');raydata=load(frozen)['scope']['rt']['grounding'];rays=[]
for rr in raydata:
 x=rr['source'];i=rr['id'];t=next(o for o in load(X/'native11'/scene/'delta.json')['lamp']['records']if o['id']==i)
 for j,u in enumerate(t['rays']):rays.append((i,j,np.stack([x,np.array(u['xyz'])+[0.,0.,.07]])))
@lru_cache(maxsize=90)
def part(i):
 v,q=readmesh(r/obs[i]['mesh']);assert digest(v)==obs[i]['xyz_sha256']and digest(q)==obs[i]['tri_sha256'];return v[q]
def overlap(lo,hi,k):return ((box[k][0]<=hi)&(box[k][1]>=lo)).all()
def fit(v,idx,crown):
 if collide(v[idx],crown):return v,0.,0.
 high=v[:,2]==v[:,2].max();assert np.unique(v[:,2]).size==2
 for step in (0.,.035,.070,.105,.14):
  choices=[]
  for deg in (range(0,360,15)if step else [0]):
   theta=math.radians(deg);delta=np.array([math.cos(theta),math.sin(theta)])*step
   def apply(d):
    a=v.copy();a[high,:2]+=delta;a[high,2]+=d;return a
   lo,hi=0.,.285
   if not collide(apply(hi)[idx],crown):continue
   for _ in range(17):
    mid=(lo+hi)*.5
    if collide(apply(mid)[idx],crown):hi=mid
    else:lo=mid
   w=apply(hi+.008);assert collide(w[idx],crown);choices.append((hi+.008,deg,w))
  if choices:
   d,_,w=min(choices,key=lambda o:o[:2]);return w,d,float(np.max(np.linalg.norm(w[:,:2]-v[:,:2],axis=1)))
 return v,0.,0.
for k,o in rows.items():
 p=o['parent'];a=part(p);v=z['v'+k];idx=z['f'+k];assert collide(v[idx],a)==o['display'];w,d,h=fit(v,idx,a);b=w[idx];lo,hi=w.min(0)-1e-4,w.max(0)+1.e-4;blocked=[];beam=[];mesh=trimesh.Trimesh(w,idx,process=False)
 for other in obs:
  if other in (k,p)or not overlap(lo,hi,other):continue
  if collide(b,part(other)):blocked.append(other)
 for i,j,ray in rays:
  if ((ray.max(0)>=lo)&(ray.min(0)<=hi)).all() and collide(ray,b,True):beam.append([i,j])
 payload['v'+k]=w;payload['f'+k]=idx;rec=records[k]=dict(parent=p,contact=collide(b,a),extend=d,xy=h,bottom=float(np.max(np.abs(w[w[:,2]==w[:,2].min()]-v[v[:,2]==v[:,2].min()]))),watertight=bool(mesh.is_watertight and mesh.is_winding_consistent and mesh.volume>0),blocked=blocked,rays=beam)
 if d or not rec['contact'] or blocked or beam:print('FITTING',k,rec)
for i,k in enumerate(rows):
 for h in list(rows)[:i]:
  a,b=[payload['v'+n][payload['f'+n]]for n in (k,h)];
  if ((a.max((0,1))>=b.min((0,1)))&(a.min((0,1))<=b.max((0,1)))).all():assert not collide(a,b),(k,h)
out=R/'fit13.npz';assert not out.exists();np.savez_compressed(out,**payload);save(R/'fit13.json',dict(script=sha(__file__),source=sha(frozen),baseline=sha(ref),display=sha(m0),pairs_before=sum(x['rt']for x in rows.values()),display_before=sum(x['display']for x in rows.values()),rows=records,mesh=sha(out),rays=len(rays),scope='Ablation on all parented supports of all transferred crown meshes. Does not assert a full-scene pass.'));print('CONTACT',len(rows),sum(x['contact']for x in records.values()),'RAYS',len(rays))
