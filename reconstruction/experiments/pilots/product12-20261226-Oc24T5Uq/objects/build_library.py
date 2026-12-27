"""Reusable source-registered, two-manifold vehicle library; truth is verified with CGAL."""
from repair import *
import manifold3d as md
from scipy.spatial import ConvexHull
from itertools import combinations
def csg(v,f):
 m=md.Manifold(md.Mesh64(dv(v),np.ascontiguousarray(f,dtype=np.uint64)))
 assert m.status()==md.Error.NoError and m.volume()>0,m.status()
 return m
def extract(m):
 assert m.status()==md.Error.NoError and m.volume()>0,m.status()
 t=m.to_mesh64()
 return reindex(np.asarray(t.vert_properties)[:,:3],np.asarray(t.tri_verts))
def combined(all):
 return md.Manifold.batch_boolean(all,md.OpType.Add)
def box(lo,hi):
 return md.Manifold.cube(tuple(np.array(hi)-lo)).translate(tuple(lo))
def flip_slivers(v,f,tol=1e-7):
 f=f.copy()
 for i in np.argsort(area2(v[f])):
  a=f[i].copy()
  if area2(v[f[i:i+1]])[0]>tol:break
  ix=np.argmax(sq(v[a]-v[np.roll(a,-1)]))
  k,l,p=np.roll(a,-ix)
  j=next(j for j in np.flatnonzero((f==k).any(1)&(f==l).any(1)) if j!=i)
  q=next(r for r in f[j] if r!=k and r!=l)
  f[i]=[p,k,q];f[j]=[p,q,l]
 return v,f
def door():
 v,f=truck('door');loop=openloop(v,f)[0]
 # Original corrugated door and handle, stitched to a flat inner panel.
 v[:,1]*=1.002
 v[:,2]=(v[:,2]-v[:,2].mean())*1.002+v[:,2].mean()
 a=np.arange(len(v),len(v)+len(loop));g=np.array(loop)
 u=v[g].copy();u[:,0]=u[:,0].max()+.015
 q=np.array([u[:,0].max(),0.,u[:,2].mean()])
 sides=np.vstack([np.c_[g,a,np.roll(a,-1)],np.c_[g,np.roll(a,-1),np.roll(g,-1)],
                       np.c_[np.roll(a,-1),a,np.full(len(a),len(v)+len(g))]])
 v=dv(np.vstack((v,u,q)));f=iv(np.vstack((f,sides)))
 verify(v,f)
 return v,f
def hull(v):
 h=ConvexHull(v)
 f=h.simplices.copy();a,b,c=v[f].transpose(1,0,2)
 i=np.sum(np.cross(b-a,c-a)*h.equations[:,:3],1)<0
 f[i]=f[i,::-1];return reindex(v,f)
def truck_body():
 pieces=connected(*truck('body'));items=[]
 for v,f in pieces:
  if len(f)>100:v,f=flip_slivers(v,f)
  elif len(naked(f))==6:
   v,f=hull(v);v[v[:,0]==v[:,0].min(),0]-=.004;v[v[:,2]==v[:,2].min(),2]-=.003
  elif len(naked(f)):
   v,f=cap(v,f);v[v[:,2]==v[:,2].min(),2]-=.003
  elif len(f)==28:
   side=np.sign(v[:,0].mean());v[np.abs(v[:,0])==np.abs(v[:,0]).min(),0]-=.003*side
  verify(v,f)
  items.append(csg(v,f))
 items.append(csg(*door()))
 m=combined(items)
 v,f=extract(m.simplify(.0005));verify(v,f)
 return v,f
def bus_body(wh):
 a=np.load(ASSETS/'bus.npz')
 V,F,n=a['v'],a['f'],a['names']
 parts=connected(*reindex(V,F[n[F[:,0]]=='body']))
 body=combined([box(v.min(0),v.max(0)) for v,f in parts])
 # Union the original 22 coach solids and cut four genuine transverse wheel wells.
 for v,f in wh:
  lo,hi=v.min(0),v.max(0);c=(lo+hi)*.5
  r=(hi[2]-lo[2])*.5+.095
  arch=md.Manifold.cylinder(1.0,r,r,40,True).rotate((90.,0.,0.)).translate((c[0],np.sign(c[1])*(min(abs(lo[1]),abs(hi[1]))+.445),c[2]))
  body=body-arch
 return extract(body.simplify(.00004))
def repair_pickup(v,f):
 # The cargo-bed skin and top of the rear arch shared two interior contact points.
 # Identify the upward horizontal cargo floor on the rear axle through face normals.
 v=v.copy();t=v[f];a,b,c=t.transpose(1,0,2);nn=np.cross(b-a,c-a)
 k=np.flatnonzero((nn[:,2]>.8)&(np.ptp(t[:,:,2],axis=1)<1.e-6)&(t[:,:,0].mean(1)<0))
 for z in np.unique(t[k,0,2]):
  for i in k[t[k,0,2]==z]:
   flat=sh.Polygon(t[i,:,:2])
   ix=(abs(v[:,2]-z)<1e-5)&sh.contains_xy(flat,v[:,0],v[:,1])
   if ix.any():
    v[ix,2]-=.001
 verify(v,f)
 return v,f
def tracks():
 # A separate two-track class, no conversion into wheeled vehicles.
 shapes=[];ids=[]
 for s in SITES:
  d,z=raw(s)
  for x in rows(d,'V'):
   if tag(x)!='tracked':continue
   m=original(x,z,'matrix').astype(float)
   v=world(original(x,z,'v'),np.linalg.inv(m))
   shapes.append(v.reshape(-1,8,3));ids.append((s,x['key']))
  z.close()
 assert shapes and np.max(np.abs(np.array(shapes)-shapes[0]))<1.e-4
 bounds=[(a.min(0).round(4),a.max(0).round(4)) for a in shapes[0]]
 moving=[box(a,b) for a,b in bounds if a[2]<=1.e-4];assert len(moving)==2
 body=combined([box(a,b) for a,b in bounds if a[2]>1.e-4])
 return [extract(body),*[extract(p.translate((0.,0.,-.003))) for p in moving]],ids
def raw_stats(t):
 a=np.load(ASSETS/(t+'.npz'));v=a['v'];f=a['f']
 before=counts(f)
 v,f=weld(v,f,2.e-5)
 check=verify(v,f,False)
 return dict(raw_open=before[0],raw_nonmanifold=before[1],after_weld=check)
def build():
 lib.mkdir(exist_ok=True)
 ledger=load(ASSETS/'library.json')
 oldfile=M44/'results/b_block/closed_car.npz'
 old=np.load(oldfile)
 parents=load(M44/'results/b_block/closed_car.json')
 data={}
 for t in sorted(ledger['choices'])+['tracked']:
  print('preparing',t,flush=True)
  info={}
  if t=='tracked':
   pieces,ids=tracks()
   info.update(trace=ids,method='independent two-track proxy, union upper six-box source and original running surfaces')
  else:
   file=ASSETS/(t+'.npz')
   digest=sha(file);assert digest==ledger['choices'][t]['sha256']
   source=np.load(file);n=source['names'];V=source['v'];F=source['f']
   info.update(origin_sha=digest,raw=raw_stats(t),source=ledger['attribution'])
   if t+'_part' in old:
    assert any(p['asset']==t and p['digest']==digest for p in parents.values())
    v,f,l=[old[t+'_'+s] for s in ('v','f','part')]
    pieces=[reindex(v,f[l==i]) for i in range(5)]
    info.update(method='M4.4 closed source and fresh intersection validation',closed_parent_sha=sha(oldfile))
    if t in ['suv','flatbed']:
     tol={'suv':.002,'flatbed':.0005}[t]
     a,b=pieces[0];v,f=extract(csg(a,b).simplify(tol));verify(v,f)
     info.update(precision_repair='remove nearly coplanar slivers to remain closed at float32 world origin',simplify_m=tol,
                 area_before=float(area2(a[b]).sum()/2),area_after=float(area2(v[f]).sum()/2),volume_before=vol(a[b]),volume_after=vol(v[f]))
     if t=='suv':
      # The cargo underside's rear lamp has a tangential lip only ~9 microns
      # off the vertical skin. Resolve it before world-space float32 conversion.
      lip=(abs(v[:,0]+1.78284585)<2.e-6)&(abs(v[:,2]-.38858905)<2.e-6)
      assert lip.sum()==2
      v[lip,0]-=.001
      info['lamp_clearance_adjustment_m']=.001
     pieces[0]=v,f
    if verify(*pieces[0],False)['cgal']==5:
     before=pieces[0][0].copy()
     pieces[0]=repair_pickup(*pieces[0])
     info.update(repair='remove tangencies of cargo floor and rear arch',moved_vertices=int(np.count_nonzero(before[:,2]!=pieces[0][0][:,2])),max_adjustment=.001)
   else:
    wh=[]
    for w in sorted(set(n)):
     if not w.startswith('wheel'):continue
     a,b=weld(V,F[n[F[:,0]]==w],2.e-5)
     if len(naked(b)):a,b=cap(a,b)
     if t=='box_truck':a,b=flip_slivers(a,b,tol=.00002)
     verify(a,b)
     wh.append((a,b))
    assert len(wh)==4
    if t=='box_truck':
     body=truck_body();info.update(method='weld and split T-junctions, flip sliver, cap rear door and body accessories, boolean union')
    elif t=='bus':
     body=bus_body(wh);info.update(method='union 22 original panels and cut four wheel wells')
    else:raise ValueError(t)
    pieces=[body,*wh]
   # Restore the source contact order, independent of wheel naming.
   centers=np.array([((v.min(0)+v.max(0))*.5)[:2] for v,f in pieces[1:]])
   c=contacts(t)
   order=np.argmin(sq(c[:,None,:2]-centers[None,:,:]),1)
   assert len(set(order))==4 and np.max(abs(c[:,:2]-centers[order]))<1.e-4,(t,c,centers)
   pieces=[pieces[0]]+[pieces[j+1] for j in order]
   K=np.array([s.startswith('wheel') for s in n])
   a=V[K];b=np.vstack([u for u,_ in pieces[1:]])
   err=max(cKDTree(a).query(b)[0].max(),cKDTree(b).query(a)[0].max())
   assert err<.0001,(t,err)
   info.update(wheel_vertex_max_m=err,full_bounds_change_m=np.abs(np.array([V.min(0),V.max(0)])-np.array([np.vstack([v for v,f in pieces]).min(0),np.vstack([v for v,f in pieces]).max(0)])).max())
  info.update(parts=[verify(v,f) for v,f in pieces],combined=verify(*stack(pieces)))
  src=dict(n=len(pieces),contacts=contacts(t))
  for i,(v,f) in enumerate(pieces):src.update({'v'+str(i):v,'f'+str(i):f})
  np.savez(lib/(t+'.npz'),**src)
  info['sha']=sha(lib/(t+'.npz'));data[t]=info
  print(t,info['combined'],info.get('wheel_vertex_max_m'),flush=True)
 dump(lib/'manifest.json',data)
if __name__=='__main__':build()
