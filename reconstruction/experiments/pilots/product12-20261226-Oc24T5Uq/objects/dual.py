"""Smallest verified local trim against a second version, after settled base clearance.
Production and tests use the exact same CGAL predicates on all affected bodies in both precisions.
"""
from trim import *
from recheck import collide
def quant(mesh):
 return dv(mesh[0].astype('f')),mesh[1]
def close_index(solids):
 names=list(solids);bounds=[]
 for name in names:
  v,f=solids[name]
  a,b=BBox(v);bounds.append(sh.box(*(a[:2]-.001),*(b[:2]+.001)))
 return names,sh.STRtree(bounds)
def nearby(mesh,index,solids):
 v,f=mesh;a,b=BBox(v);names,tree=index
 return {names[i]:solids[names[i]] for i in sorted(tree.query(sh.box(*(a[:2]-.001),*(b[:2]+.001))))
         if not far(np.array([a-.001,b+.001]),BBox(solids[names[i]][0]))}
def conflict(mesh,targets):
 if not targets:return {}
 q=quant(mesh)
 hits={}
 for k,m in targets.items():
  modes=[]
  if collide(mesh,m):modes.append('world_f64')
  if collide(q,quant(m)):modes.append('world_f32')
  if modes:hits[k]=modes
 return hits
def volume(m):
 if m.status()!=md.Error.NoError:raise ValueError(str(m.status()))
 return max(0.,float(m.volume()))
def cutsolid(src,avoided,jobs,margin,strategy):
 if strategy=='normal':
  cuts=[]
  for v,f in jobs.values():
   j=jacket(v,f,margin)
   verify(j,f)
   cuts.append(csg(j,f))
  return src-combined(cuts)
 if strategy=='axis':
  # Local support of a tiny shell dilation, clipped above the source crown's bounding box.
  # Use a union of translated copies instead of a global planar envelope.
  return src-combined([avoided.translate(tuple(delta))for delta in [np.zeros(3),*np.eye(3)*margin,*np.eye(3)*-margin]])
 if strategy=='roof':
  cuts=[]
  for v,f in jobs.values():
   j=dual_height(v,f,margin)
   verify(j,f)
   cuts.append(csg(j,f))
  return src-combined(cuts)
 raise ValueError(strategy)
def subtract(mesh,hits,extra,primary,H):
 v,f=mesh
 src=csg(v,f);V=volume(src);jobs={k:extra[k]for k in hits};clashes=[csg(*m)for m in jobs.values()]
 raw=combined(clashes);exact=volume(src^raw)
 size=max(1.,float(abs(v).max()))
 unit=float(np.spacing(np.float32(size)))
 choices=[];tried=[]
 lo,hi=BBox(v);avoid=raw^md.Manifold.cube(tuple(hi-lo+.08)).translate(tuple(lo-.04))
 for multiple in [2.,4.,8.,16.,32.,64.,128.,256.]:
  margin=max(multiple*unit,.00002)
  for method in ('normal','axis','roof'):
   attempt=dict(method=method,margin_m=margin);tried.append(attempt)
   try:
    new=cutsolid(src,avoid,jobs,margin,method)
    for tol in [0.,2*unit,.0001]:
     try:
      result=extract(new if not tol else new.simplify(tol))
      a,g=result
      verify(a,g);verify(*quant(result))
      if conflict(result,extra) or conflict(result,primary):raise ValueError('context conflict')
      clear=H.local(a[g])
      if not (2<=clear<=3):raise ValueError('support out of range')
      updated=csg(a,g);loss=V-volume(updated)
      if loss<exact-1.e-7:raise ValueError('not a pure subtraction')
      attempt['loss_m3']=loss
      attempt['simplify_m']=tol
      choices.append((loss,multiple,method,result,clear,tol,margin))
      break
     except Exception as e:attempt['last_no_match']=str(e)[:100]
   except Exception as err:attempt['refusal']=str(err)[:100]
  # Every option is a subtraction. Once one verified safety margin was found,
  # expanding it again cannot justify a larger loss. Retain the smallest actual loss.
  if choices:break
 record=dict(replacements=hits,volume_before_m3=V,overlap_m3=exact,world_resolution_m=unit,attempts=tried)
 if not choices:return mesh,dict(**record,status='unresolved')
 loss,multiple,method,result,clear,tol,margin=min(choices,key=lambda w:w[:3])
 a,g=result;updated=csg(a,g)
 q=csg(*quant(result))
 distance=min(q.min_gap(csg(*quant(item)),.02)for item in jobs.values())
 added=volume(updated-src)
 record.update(status='subtracted',strategy=method,margin_m=margin,simplification_m=tol,
   removed_m3=loss,extra_buffer_m3=loss-exact,added_m3=added,retained_fraction=volume(updated)/V,
   before_components=len(connected(v,f)),after_components=len(connected(a,g)),volume_after_m3=volume(updated),
   min_distance_to_replacements_f32_m=distance,clearance_m=clear)
 return result,record
if __name__=='__main__':
 for s in SITES:
  q=load(E/'runs/v3cross/qa/cross/lod22'/(s+'.json'))
  if not q['hits']:continue
  H=Surface(s);base=collection(P/'buildings/resolved/base'/s)
  lod=collection(P/'buildings/lod22'/s)
  bi=close_index(base);li=close_index(lod)
  for k in sorted(set(h['part']for h in q['hits'])):
   m=exchange.read(OUT/s/(k+'.npz'),True);mesh=m['v'],m['f']
   near=nearby(mesh,li,lod);existing=nearby(mesh,bi,base)
   hits=conflict(mesh,near)
   clipped,d=subtract(mesh,hits,near,existing,H)
   print(s,k,json.dumps(d),flush=True)
def account(rows):
 kept=[v for v in rows.values() if v.get('status')=='subtracted']
 return dict(crowns=len(rows),pairs=sum(len(v['replacements'])for v in rows.values()),
   removed_m3=sum(v['removed_m3']for v in kept),overlap_m3=sum(v['overlap_m3']for v in kept),
   additional_buffer_m3=sum(v['extra_buffer_m3']for v in kept),added_m3=sum(v['added_m3']for v in kept),
   minimum_retained_fraction=min((v['retained_fraction']for v in kept),default=None),
   min_distance_to_replacements_f32_m=min((v['min_distance_to_replacements_f32_m']for v in kept),default=None),
   failed=sorted(k for k,v in rows.items()if v.get('status')!='subtracted'))
