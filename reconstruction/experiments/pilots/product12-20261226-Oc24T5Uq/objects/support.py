from mesh import *
import sys
import importlib.util
_sampler=importlib.util.spec_from_file_location('surface_sampler',P/'terrain'/'sampler.py')
_sampling=importlib.util.module_from_spec(_sampler)
_sampler.loader.exec_module(_sampling)
Terrain=_sampling.Terrain
class Surface(Terrain):
 """Small exact subsets from the published height sampler (se-sw-ne diagonal SW to NE)."""
 def __init__(self,site,root=None):
  super().__init__(site,root or TERRAIN)
 def rect(self,b,pad=0):
  q=np.asarray(b).reshape(2,2)
  lo,hi=(q-self.origin)/self.step
  i,j=np.maximum(0,np.floor(lo-1.e-6).astype(int)-pad)
  I,J=np.minimum(self.shape[::-1],np.ceil(hi+1.e-6).astype(int)+pad)
  if I<=i or J<=j:return np.empty((0,3,3))
  y,x=np.mgrid[j:J,i:I]
  xy=np.column_stack([x.ravel(),y.ravel()])
  p=(xy[:,None,:]+np.array([[0,0],[1,0],[1,1],[0,1]]))*self.step+self.origin
  xyz=np.concatenate([p,self.z[y.ravel(),x.ravel(),:,None]],axis=2)
  return xyz[:,[[0,1,2],[0,2,3]]].reshape(-1,3,3)
 def under(self,v):
  q=v.reshape(-1,3)[:,:2]
  return self.rect(np.array([q.min(0),q.max(0)]))
 def local(self,v):
  g=self.under(v)
  return gap(v,g) if len(g) else np.nan
def BBox(v):
 return np.array([v.min(0),v.max(0)])
def far(bounds,other):
 return np.any(bounds[1]<other[0]) or np.any(bounds[0]>other[1])
def envelope(v):
 return sh.convex_hull(sh.multipoints(v[:,:2]))
def collection(path,kinds=None):
 result={}
 for p in sorted(path.glob('*.npz')):
  if p.name.startswith('.'):continue
  q=exchange.read(p,coded=True)
  if kinds is None or q['kind'] in kinds:result[q['oid']]=(q['v'],q['f'])
 return result
class Context:
 def __init__(self,items):
  self.items=[];self.names=[];self.poly=[];self.bounds=[]
  for k,(v,f) in items.items():
   self.items.append(v[f]);self.names.append(k);self.poly.append(envelope(v));self.bounds.append(BBox(v))
  self.index=sh.STRtree(self.poly)
 def overlaps(self,T,except_ids=()):
  v=T.reshape(-1,3);b=BBox(v)
  result=[]
  for j in self.index.query(sh.box(*b[0,:2],*b[1,:2])):
   key=self.names[j]
   if key in except_ids or far(b,self.bounds[j]):continue
   p=self.items[j]
   sub=p[((p.max(1)>=b[0])&(p.min(1)<=b[1])).all(1)]
   if len(sub) and hit(T,sub):result.append(key)
   elif sh.covers(self.poly[j],sh.Point(v[0,:2])) and self.bounds[j][0,2]<v[0,2]<self.bounds[j][1,2]:
    # Fully contained components have no crossing faces. Confirm with odd/even vertical ray parity.
    w=v[0];dx=p[:,1]-p[:,0];dy=p[:,2]-p[:,0];a=w-p[:,0]
    den=dx[:,0]*dy[:,1]-dx[:,1]*dy[:,0]
    den[np.abs(den)<1.e-16]=np.nan
    u=(a[:,0]*dy[:,1]-a[:,1]*dy[:,0])/den
    r=(dx[:,0]*a[:,1]-dx[:,1]*a[:,0])/den
    z=p[:,0,2]+u*dx[:,2]+r*dy[:,2];sel=(u>=0)&(r>=0)&(u+r<=1)&(z>w[2])
    if len(np.unique(np.round(z[sel],8)))%2:result.append(key)
  return result
def obstacles(s):
 solids=collection(CONTEXT/s)
 if OVERLAY is not None:
  for q in BRANCHES[1:]:solids.update({'settled/'+k:x for k,x in collection(q/s).items()})
  solids.update({'lod22/'+k:x for k,x in collection(OVERLAY/s).items()})
 return Context(solids)
def provenance(x):
 p=x['props']
 return dict(source=x['name'],source_key=x['key'],source_mesh=x['mesh'],
     raw_status=p.get('status','review' if p.get('待复核') else 'inventory'),source_file='inputs/raw.npz',
     fit_source='registered_legacy_proxy',source_original_id=p.get('object_id',p.get('uid',x['name'])))
