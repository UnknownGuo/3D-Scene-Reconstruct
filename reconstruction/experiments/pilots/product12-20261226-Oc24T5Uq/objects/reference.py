from mesh import *
from scipy.spatial import ConvexHull
from itertools import combinations
def overlap(t,u):
 return np.all(t.max((0,1))>=u.min((0,1))) and np.all(t.min((0,1))<=u.max((0,1))) and hit(t,u)
def rect(v):
 return sh.convex_hull(sh.multipoints(v[:,:2]))
def pairhits(scene):
 keys=list(scene)
 poly=[rect(scene[k].reshape(-1,3)) for k in keys]
 if not keys:return []
 a,b=sh.STRtree(poly).query(poly,predicate='intersects')
 return [(keys[i],keys[j]) for i,j in zip(a,b) if i<j and overlap(scene[keys[i]],scene[keys[j]])]
def inspect(site):
 data,z=raw(site);summary={};vkeys={}
 for x in rows(data,'V'):
  t=tag(x);parts=template(t)
  T=original(x,z,'matrix').astype(float);v,f=stack(parts)
  xyz=world(v,T)
  k=oid(x);q=verify(xyz.astype('f'),f,False)
  vkeys[k]=xyz[f]
  lo,hi=np.array(x['bbox'])
  e=float(np.max(abs(np.array([xyz.min(0),xyz.max(0)])-[lo,hi])))
  summary[k]=dict(asset=t,bounds_difference=e,nonmanifold=q['cgal'])
 bad=[(k,r) for k,r in summary.items()if r['bounds_difference']>.15 or r['nonmanifold']]
 pairs=pairhits(vkeys)
 print(site,len(summary),'peak source diff',max((s['bounds_difference'] for s in summary.values()),default=0.),'bad',len(bad),'examples',bad[:2],'car hits',pairs[:8],flush=True)
 dump('qa/'+site+'_initial.json',dict(summary=summary,bad=bad,overlap=pairs))
if __name__=='__main__':
 for s in SITES:inspect(s)
