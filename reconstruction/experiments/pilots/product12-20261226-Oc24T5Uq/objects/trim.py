from green_geometry import *
from functools import lru_cache
import manifold3d as md
def jacket(v,f,radius):
 # Expand along an angle-weighted average of the solid's incident outward normals.
 t=v[f];N=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);N/=np.maximum(1e-18,np.sqrt(sq(N)))[:,None]
 nn=np.zeros_like(v)
 for i in range(3):
  a=t[:,(i+1)%3]-t[:,i]
  b=t[:,(i+2)%3]-t[:,i]
  ang=np.arctan2(np.sqrt(sq(np.cross(a,b))),np.sum(a*b,axis=1))
  np.add.at(nn,f[:,i],N*ang[:,None])
 return v+radius*nn/np.maximum(1.e-8,np.sqrt(sq(nn)))[:,None]
def protective_zone(v,f,margin):
 t=v[f];normal=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
 use=t[normal[:,2]>1.e-10,:,:2]
 if not len(use):raise ValueError('flat')
 cover=sh.union_all(sh.polygons(use))
 cover=sh.buffer(cover,margin,quad_segs=2,join_style='mitre').simplify(.003)
 lo,hi=v[:,2].min()-margin,v[:,2].max()+margin
 slabs=[]
 for poly in sh.get_parts(cover):
  if not poly.area>.00002:continue
  rings=[r for r in [poly.exterior,*poly.interiors] if len(r.coords)>3]
  section=md.CrossSection([np.ascontiguousarray(np.array(r.coords)[:-1,:2]) for r in rings],md.FillRule.EvenOdd)
  slabs.append(section.extrude(hi-lo).translate((0,0,lo)))
 if not slabs:raise ValueError('empty')
 return combined(slabs)
def dual_height(v,f,walk=.00015):
 # Thin legacy high surfaces have one upper and one lower node for every XY.
 # Give only the side boundary a matched horizontal offset and offset both
 # surfaces vertically beyond the local slope times this displacement.
 xy,ix,count=np.unique(v[:,:2],axis=0,return_inverse=True,return_counts=True)
 if not (count==2).all():return jacket(v,f,.003)
 ix=ix.ravel()
 t=v[f];nn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
 side=abs(nn[:,2])<1e-10
 if not side.any():return jacket(v,f,.003)
 up=np.full(len(xy),-np.inf);np.maximum.at(up,ix,v[:,2])
 sign=np.where(v[:,2]==up[ix],1.,-1.)
 side_norm=nn[side,:2];side_norm/=np.sqrt(sq(side_norm))[:,None]
 grad=np.zeros_like(xy)
 for j in range(3):np.add.at(grad,ix[f[side,j]],side_norm)
 grad=grad/np.maximum(.1,np.sqrt(sq(grad)))[:,None]
 ratio=np.max(np.sqrt(sq(nn[~side,:2]))/abs(nn[~side,2]))
 q=v.copy();q[:,:2]+=grad[ix]*walk;q[:,2]+=sign*max(.006,walk*(ratio+1.5))
 return q
def crop(v,f,keys,solids,obs,H):
 src=csg(v,f);attempts=[];prev=vol(v[f])
 options=[]
 for i,method in enumerate(['thin_sheet','minimal_sheet','outward','outward_fine','outward_min','axis_offsets','tight_prism','wide_prism','shrink']):
  try:
   if method=='shrink':
    # Only last-resort minor radial contraction.
    for step in [.98,.94,.89,.82,.76]:
     q=v.copy();q[:,:2]=(q[:,:2]-q[:,:2].mean(0))*step+q[:,:2].mean(0)
     if not obs.overlaps(q[f]):break
    u,g=q,f
   elif method=='axis_offsets':
    # Subtract the true volume plus six small translates before resorting to
    # vertical footprint prisms. This preserves canopy beneath high open ledges.
    out=src
    for key in keys:
     a,b=solids[key]
     u=csg(a,b)
     lo=v.min(0)-.1;hi=v.max(0)+.1
     region=u^md.Manifold.cube(tuple(hi-lo)).translate(tuple(lo))
     for offset in [np.zeros(3),*np.eye(3)*.003,*np.eye(3)*-.003]:
      out=out-region.translate(tuple(offset))
    u,g=extract(out.simplify(.00008))
   else:
    cuts=[]
    for key in keys:
     a,b=solids[key]
     if method in ('thin_sheet','minimal_sheet'):
      j=dual_height(a,b,.00015 if method=='thin_sheet' else .00006)
      if verify(j,b,False)['cgal']:raise ValueError('bad sheet')
      cuts.append(csg(j,b))
     elif method.startswith('outward'):
      j=jacket(a,b,dict(outward=.012,outward_fine=.003,outward_min=.00055)[method])
      if verify(j,b,False)['cgal']:raise ValueError('bad offset')
      cuts.append(csg(j,b))
     else:cuts.append(protective_zone(a,b,.022 if method=='tight_prism' else .095))
    out=src-combined(cuts)
    u,g=extract(out.simplify(.00002 if method in ('outward_min','thin_sheet','minimal_sheet') else .0005))
   if not acceptable(u,g):raise ValueError('non-manifold after cut')
   if obs.overlaps(u[g]):raise ValueError('obstacle remains')
   c=H.local(u[g])
   if c>2.96:
    q=u.copy();q[:,2]-=c-2.88
    if not obs.overlaps(q[g]) and acceptable(q,g):u=q
   c=H.local(u[g])
   ratio=vol(u[g])/prev
   options.append((not 2.<c<3.,-ratio,u,g,method,c,ratio))
   if ratio>.95 and c<2.96:break
  except Exception as e:attempts.append((method,str(e)))
 if options:
  _,_,u,g,method,c,ratio=min(options,key=lambda x:x[:2])
  return u,g,dict(strategy=method,source_hits=keys,volume_retained=ratio,clearance_m=c,attempts=attempts)
 return v,f,dict(strategy='unresolved',source_hits=keys,volume_retained=1.,clearance_m=H.local(v[f]),attempts=attempts)
if __name__=='__main__':
 for s in SITES:
  records=load(Path('stage/qa')/(s+'_trees.json'))['objects']
  rec={k:q for k,q in records.items() if q['other_hits']}
  if not rec:continue
  solids=collection(P/'buildings/base'/s)
  solids.update(collection(Path('stage/out')/s,{'vehicle','pier','bridge'}))
  obs=Context(solids);H=Surface(s,os.environ.get('SURFACE'))
  results={}
  for k,q in rec.items():
   data=exchange.read(Path('stage/out')/s/(k+'.npz'),True)
   try:v,f,d=crop(data['v'],data['f'],q['other_hits'],solids,obs,H)
   except Exception as e:
    print('failed',s,k,e,flush=True);continue
   results[k]=d
  dump('qa/'+s+'_trim.json',results)
  print(s,len(rec),Counter(v['strategy'] for v in results.values()),
     'retained',np.percentile([v['volume_retained']for v in results.values()],[0,10,50,95,100]),
     'c',np.percentile([v['clearance_m']for v in results.values()],[0,10,50,95,100]),flush=True)
