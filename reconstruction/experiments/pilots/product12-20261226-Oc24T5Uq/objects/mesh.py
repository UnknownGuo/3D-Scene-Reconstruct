from base import *
import ctypes as C
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from functools import lru_cache
from collections import Counter
import shapely as sh
dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
ci=C.c_int
native=C.CDLL(str(E/'physical.so'));clipped=C.CDLL(str(E/'clip.so'))
native.verify.argtypes=[dp,ci,ip,ci];native.verify.restype=ci
native.hit.argtypes=[dp,ci,dp,ci];native.hit.restype=ci
clipped.closest.argtypes=[dp,ci,dp,ci,dp];clipped.closest.restype=None
def dv(a):return np.ascontiguousarray(a,dtype=np.float64)
def iv(a):return np.ascontiguousarray(a,dtype=np.int32)
def hit(a,b):
 a=dv(a);b=dv(b);assert a.shape[1:]==b.shape[1:]==(3,3)
 x=native.hit(a,len(a),b,len(b));assert x>=0;return bool(x)
def gap(a,b,details=False):
 a=dv(a);b=dv(b);assert a.shape[1:]==b.shape[1:]==(3,3)
 out=np.zeros((len(b),5));clipped.closest(a,len(a),b,len(b),out)
 if details:return out
 return out[:,0].min(initial=1.e10)
def sq(v):return np.einsum('...i,...i->...',v,v)
def area2(t):return np.sqrt(sq(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])))
def vol(t):
 a,b,c=(t-t[0,0]).transpose(1,0,2)
 return float(np.einsum('ij,ij->',a,np.cross(b,c))/6.)
def pos(v,f):
 return f if vol(v[f])>0 else f[:,::-1]
def reindex(v,f):
 q,ids=np.unique(f,return_inverse=True)
 return dv(v[q]),iv(ids.reshape(-1,3))
def stack(items):
 V=[];F=[];k=0
 for v,f in items:
  V.append(v);F.append(f+k);k+=len(v)
 return dv(np.vstack(V)),iv(np.vstack(F))
def connected(v,f):
 edges=f[:,[0,1,2]].ravel();other=f[:,[1,2,0]].ravel()
 a=coo_matrix((np.ones(len(edges)),(edges,other)),shape=(len(v),len(v)))
 n,l=connected_components(a,directed=False)
 return [reindex(v,f[l[f[:,0]]==k]) for k in np.unique(l)]
def counts(f):
 e=np.stack([f.ravel(),f[:,[1,2,0]].ravel()],1)
 h=e.max()+1
 u,c=np.unique(e.min(1).astype('int64')*h+e.max(1),return_counts=True)
 return int(np.sum(c==1)),int(np.sum(c>2))
def verify(v,f,strict=True):
 v=dv(v);f=iv(f)
 assert v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all()
 assert f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.min()==0 and f.max()<len(v)
 err=native.verify(v,len(v),f,len(f))
 a,b=counts(f);volu=vol(v[f])
 result=dict(vertices=len(v),faces=len(f),open_edges=a,non_manifold_edges=b,
  cgal=err,cgal_status={0:'closed_no_self_intersection',1:'degenerate',2:'bad_face',3:'open',4:'non_manifold_vertex',5:'self_intersection',9:'exception'}[err],
  min_area=float(area2(v[f]).min()/2),volume=volu)
 if strict and (err or a or b or volu<=0):raise ValueError(result)
 return result
def weld(v,f,eps=2e-6):
 v=dv(v);p=np.arange(len(v))
 for a,b in cKDTree(v).query_pairs(eps,output_type='ndarray'):
  while a!=p[a]:a=p[a]
  while b!=p[b]:b=p[b]
  p[max(a,b)]=min(a,b)
 while not np.array_equal(p,p[p]):p=p[p]
 f=p[f];f=f[(np.diff(np.sort(f),axis=1)>0).all(1)]
 return reindex(v,f)
def prism(poly,z0,z1):
 import mapbox_earcut
 poly=sh.orient_polygons(poly)
 rings=[np.array(r.coords)[:-1,:2] for r in [poly.exterior,*poly.interiors]]
 V=np.vstack(rings);n=len(V)
 ends=np.cumsum(list(map(len,rings)),dtype='u4')
 f=mapbox_earcut.triangulate_float64(V,ends).astype(int).reshape(-1,3)
 s=np.arange(n);q=np.roll(s,-1);q[ends-1]=np.r_[0,ends[:-1]]
 side=np.vstack((np.c_[s,q,q+n],np.c_[s,q+n,s+n]))
 z=lambda w:np.asarray(w(V) if callable(w) else np.broadcast_to(w,(n,)))
 v=np.vstack((np.c_[V,z(z0)],np.c_[V,z(z1)]))
 return v,iv(np.vstack((f[:,::-1],f+n,side)))
def circle(xy,r,n=12):
 a=np.arange(n)*2*np.pi/n
 return sh.Polygon(np.c_[np.cos(a),np.sin(a)]*r+xy)
def template(name):
 z=np.load(lib/(name+'.npz'))
 return [(z['v'+str(i)],z['f'+str(i)]) for i in range(int(z['n']))]
