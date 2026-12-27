"""Post-export physical audit. Read immutable object packets and actual terrain triangle indices.
All geometric comparisons are repeated in the float32 world frame used for RT export.
"""
from support import *
from reference import pairhits
from cars import track_gaps
import argparse
class Actual(Surface):
 def __init__(self,s):
  super().__init__(s)
  path=TERRAIN/s/'Terrain.npz'
  assert sha(path)==self.version
  with np.load(path) as z:
   self.vertices=z['v'].astype('f')
   self.faces=z['f'].astype('i')
  n=2*np.prod(self.shape)
  self.horizontal=self.faces[:n]
  self.walls=self.vertices[self.faces[n:]]
  self.wall_tree=cKDTree(self.walls[:,:,:2].mean(1))
  H,W=self.shape
  # Confirm interpolation diagonals, ordering and all per-cell heights from the frozen TIN.
  for i in range(0,H,48):
   j=min(i+48,H)
   b=self.vertices[self.faces[2*i*W:2*j*W]]
   assert np.all(np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0])[:,2]>0)
   assert np.array_equal(b[::2,0],b[1::2,0]) and np.array_equal(b[::2,2],b[1::2,1])
   h=self.z[i:j].reshape(-1,4)
   assert np.array_equal(b[::2,:,2],h[:,[0,1,2]]) and np.array_equal(b[1::2,:,2],h[:,[0,2,3]])
   y,x=np.mgrid[i:j,0:W]
   assert np.max(abs(b[::2,0,:2].astype(float)-np.c_[x.ravel(),y.ravel()]*self.step-self.origin))<.0001
 def subset(self,V,pad=.0001):
  v=V.reshape(-1,3)
  b=np.array([v.min(0)[:2]-pad,v.max(0)[:2]+pad])
  q=(b-self.origin)/self.step
  i,j=np.maximum(0,np.floor(q[0]).astype(int))
  I,J=np.minimum(self.shape[::-1],np.ceil(q[1]).astype(int))
  if I<=i or J<=j:return np.empty((0,3,3))
  selected=self.horizontal.reshape(*self.shape,2,3)[j:J,i:I].reshape(-1,3)
  return dv(self.vertices[selected])
 def risers(self,V):
  v=V.reshape(-1,3)
  b=np.array([v.min(0),v.max(0)])
  center=b.mean(0)[:2]
  radius=np.linalg.norm(b[1,:2]-center)+self.step
  t=self.walls[self.wall_tree.query_ball_point(center,radius)]
  return t[((t.max(1)>=b[0])&(t.min(1)<=b[1])).all(1)]
 def local(self,V):
  return gap(V,self.subset(V))
 def at_raw(self,x):
  point=np.asarray(x)
  g=self.subset(point)
  if not len(g):return None
  a,b,c=g.transpose(1,0,2)
  d=np.linalg.solve(np.stack([(b-a)[:,:2],(c-a)[:,:2]],axis=2),(point[:2]-a[:,:2])[:,:,None])[:,:,0]
  keep=(d>=-1.e-10).all(1)&(d.sum(1)<=1.+1.e-10)
  z=a[:,2]+d[:,0]*(b-a)[:,2]+d[:,1]*(c-a)[:,2]
  return float(z[keep].max()) if keep.any() else None
def stats(x):
 x=np.asarray(list(x),float).ravel()
 if len(x):
  assert np.isfinite(x).all()
  return dict(n=len(x),min=float(x.min()),median=float(np.median(x)),p90=float(np.percentile(x,90)),max=float(x.max()))
 return dict(n=0)
def arrays(d):
 return d['v'].astype('f').astype(float),d['f']
def probe_vehicle(key,loc,record,H):
 parts=[];marks=[];support=[];lower=[]
 for i,n in enumerate(record['ids']):
  q=loc[n]
  assert q['meta']['assembly']==key and q['meta']['part_index']==i
  a,b=arrays(q)
  T=a[b];g=H.subset(T);r=H.risers(T)
  crossed=hit(T,g) or hit(T,r)
  w=gap(T,g,True);j=int(w[:,0].argmin());d=float(w[j,0])
  part=dict(id=n,triangles=len(T),ground_triangles=len(g),riser_triangles=len(r),crossed=crossed,
            minimum_m=d,witness_xyz=w[j,1:4],ground_face=g[j],facet=int(w[j,4]))
  parts.append(part)
  assert not crossed and d>=0,(key,n,part)
  if i:
   if record['kind']=='tracked':
    v,f=template('tracked')[i]
    lower.extend(list(track_gaps(q['transform'],v,H)))
   else:lower.append(d)
 for x in np.asarray(record['contacts']):
  h=H.at_raw(x)
  assert h is not None
  support.append(float(x[2]-h))
  marks.append(abs(h-float(H(x[:2]))))
 assert len(support)==len(lower)==4
 assert 0<=min(lower)<=max(lower)<=.06 and np.max(abs(np.asarray(support)))<=.06,(key,lower,support)
 return dict(support_gaps_m=lower,nominal_m=support,max_interpolation_delta_m=max(marks),parts=parts)
def check(s,build,root,output):
 print('audit start',s,build.name,flush=True)
 receipt=load(root/s/'ready.json')
 qp=root.parent/'qa'
 H=Actual(s);assert receipt['terrain_sha']==H.version
 items={}
 for row in receipt['objects']:
  path=root/s/(row['id']+'.npz')
  assert sha(path)==row['sha256']
  q=exchange.read(path,True)
  assert row['id']==q['oid'] and row['kind']==q['kind'] and q['oid'] not in items
  assert np.all(q['evidence']==exchange.EV.index('inferred'))
  items[q['oid']]=q
 assert set(items)=={f.stem for f in (root/s).glob('*.npz')}
 source=load(qp/(s+'_cars.json'))
 vehicles={};matrix={}
 for key,w in source['cars'].items():
  vehicles[key]=probe_vehicle(key,items,w,H)
  matrix[key]=stack([arrays(items[k]) for k in w['ids']])
 for k,v in matrix.items():verify(*v)
 pairs=pairhits({k:a[b] for k,(a,b) in matrix.items()})
 assert not pairs
 bridge={};roots={};shrubs={};crowns={}
 for name,q in items.items():
  if q['kind']=='vehicle':continue
  v,f=arrays(q);t=v[f]
  assert verify(v,f)['cgal']==0
  if q['kind']in ('trunk','shrub'):
   local=H.local(t)
   attached=hit(t,H.subset(t)) or hit(t,H.risers(t))
   record=dict(minimum_m=local,attached=attached,shaft_top_m=float(v[:,2].max()))
   if q['kind']=='trunk':
    a,b=arrays(items[q['meta']['parent']])
    record['crown_touched']=hit(t,a[b])
    record['shaft_top_gap_m']=float(gap(a[b],t[np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])[:,2]>1.e-12]))
    roots[name]=record
   else:shrubs[name]=record
  elif q['kind']=='canopy':
   gap_m=H.local(t)
   inbounds=np.isfinite(H(v[:,:2]));uncounted=int((~inbounds).sum())
   assert 2.0<=gap_m<=3.0,(s,name,gap_m)
   crowns[name]=dict(minimum_m=gap_m,outer_vertices=uncounted)
  elif q['kind']=='bridge':
   top=f[q['groups']==1];pts=v[top]
   u=np.array(q['meta']['axis']);r=pts[:,:,:2]@u
   inner=((r.mean(1)>r.min()+2.25)&(r.mean(1)<r.max()-2.25))
   bottom=t[q['groups']==2]
   clearance=H.local(bottom[inner])
   ab=H.local(t)
   assert ab>0 and clearance>.15
   bridge[name]=dict(inside_m=clearance,worst_end_m=ab,supported_piers=[],top_faces=len(top))
 for k,q in items.items():
  if q['kind']=='pier':
   t=arrays(q);a,b=arrays(items[q['meta']['parent']]);T=t[0][t[1]]
   cap=T[np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0])[:,2]>0]
   bottom=H.local(T);upper=gap(a[b],cap)
   assert bottom<=0 and 0<=upper<.004
   bridge[q['meta']['parent']]['supported_piers'].append(dict(name=k,base_m=bottom,contact_m=upper))
 assert (build/s/'ready.json').is_file()
 geom=collection(build/s)
 walls=Context({k:(v.astype('f').astype(float),f)for k,(v,f) in geom.items()})
 carwalls={k:q for k,(a,b) in matrix.items() if(q:=walls.overlaps(a[b]))}
 others=Context({**{k:(v.astype('f').astype(float),f)for k,(v,f) in geom.items()},**matrix})
 contact={}
 for k,q in items.items():
  if q['kind'] in ('vehicle','pier'):continue
  a,b=arrays(q);hits=others.overlaps(a[b])
  if hits:contact[k]=hits
 d=dict(site=s,terrain=H.version,manifest=sha(root/s/'ready.json'),building_set=str(build.relative_to(P)),
        buildings=sha(build/s/'ready.json'),denominator=len(items),n_vehicles=len(vehicles),n_wheeled=source['summary']['wheeled'],
        track_units=source['summary']['tracked'],car_pairs=pairs,car_walls=carwalls,plant_or_bridge_intersections=contact,
        tire_and_track_m=stats([x['support_gaps_m']for x in vehicles.values()]),nominal_m=stats([x['nominal_m']for x in vehicles.values()]),
        independent_sampler_delta_m=stats([x['max_interpolation_delta_m']for x in vehicles.values()]),
        max_extension_m=stats(q['suspension_m'] for q in source['cars'].values()),
        movement_xy_m=stats(np.linalg.norm(q['offset_m'])for q in source['cars'].values()),
        movement_z_m=stats(q['shift_z']for q in source['cars'].values()),
        crown_m=stats(x['minimum_m']for x in crowns.values()),
        crown_beyond_original_terrain=sum(x['outer_vertices']>0 for x in crowns.values()),
        trunk_n=len(roots),shrub_n=len(shrubs),unattached=[k for k,q in {**roots,**shrubs}.items() if not q['attached']],
        trunk_into_crown=[k for k,q in roots.items() if q['crown_touched']],trunk_top_gap_m=stats(x['shaft_top_gap_m'] for x in roots.values()),
        bridge=bridge)
 dump(output/(s+'.json'),dict(summary=d,vehicles=vehicles,roots=roots,crowns=crowns,shrubs=shrubs))
 print('verified',s,len(items),'v',len(vehicles),'cw',carwalls,'other',len(contact),list(contact)[:4],
       'support',len(d['unattached']),len(d['trunk_into_crown']),'clear',d['crown_m'],'wheels',d['nominal_m'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--building',type=Path,default=P/'buildings/release_base/base')
 p.add_argument('--output',type=Path,default=E/'qa/actual')
 p.add_argument('--root',type=Path,default=OUT)
 p.add_argument('sites',nargs='*');a=p.parse_args()
 for s in a.sites or SITES:check(s,a.building.resolve(),a.root.resolve(),a.output.resolve())
