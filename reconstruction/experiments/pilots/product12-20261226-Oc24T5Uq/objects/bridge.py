from support import *
from repair import naked
def tie(site,baseline):
 d,z=raw(site);q,a=raw(baseline)
 idx={r['name']:r for r in rows(q,'T')}
 delta=[]
 for r in rows(d,'T'):
  u=idx.get(r['name'])
  if u is None:continue
  v=original(r,z,'v');w=original(u,a,'v')
  if w.shape==v.shape:delta.append(v.mean(0)-w.mean(0))
 z.close();a.close()
 delta=np.array(delta);translation=np.median(delta,0);d=np.linalg.norm(delta,axis=1)
 assert len(d)>3 and np.percentile(d,90)<1e-4 and max(abs(translation))<1e-5
 return dict(ties=len(delta),median_delta=translation,p90_m=np.percentile(d,90),applied_translation=[0,0,0])
def make(spec,root):
 s=spec['site'];meta=load(M44/spec['trial_local']/'local.json')
 src,z=raw(spec['source']);base=load(P/'inputs'/spec['same_frame']/'raw.json')
 assert meta['parent']==base['sha256']
 x=next(u for u in src['objects'] if u['mesh']==spec['mesh'])
 v=original(x,z,'v').astype(float);f=original(x,z,'f')
 trial=np.load(M44/spec['trial_local']/'deck-actual.npy')
 assert np.array_equal(v[f],trial)
 match=tie(s,spec['same_frame'])
 H=Surface(s,os.environ.get('SURFACE'))
 n=len(v);a,b=naked(f).T
 faces=np.vstack([f,f[:,::-1]+n,np.c_[b,a,a+n],np.c_[b,a+n,b+n]])
 thickness=.18
 V=np.vstack([v,v-[0.,0.,thickness]])
 shift=max(.002-H.local(V[faces]),0.)
 V[:,2]+=shift
 check=verify(V,faces);verify(V.astype('f'),faces)
 assert shift<.10
 center=v[:,:2].mean(0);u=np.linalg.svd(v[:,:2]-center,full_matrices=False)[2][0]
 if u[np.argmax(abs(u))]<0:u*=-1
 normal=np.array([-u[1],u[0]])
 param=(v[:,:2]-center)@u;lo,hi=param.min(),param.max()
 footprint=sh.union_all(sh.polygons(v[f,:2]))
 p=spec['oid']
 mid=(v[f,:2].mean(1)-center)@u
 inner=(mid>lo+2.25)&(mid<hi-2.25)
 gap_inner=H.local(V[f[inner]+n])
 gap_all=H.local(V[faces])
 walls=obstacles(s).overlaps(V[faces])
 result=dict(bridge=p,source_sha256=src['sha256'],terrain_sha=H.version,alignment=match,
  exact_source_faces=len(f),thickness_m=thickness,global_lift_m=shift,physical=check,
  deck_min_all_m=gap_all,interior_gap_m=gap_inner,axis=u,span_m=float(hi-lo),piers=[],walls=walls)
 assert gap_inner>.15 and gap_all>0 and not walls,result
 exchange.put(root,s,p,'bridge',V,faces,'concrete','inferred',
  np.repeat([1,2,3],[len(f),len(f),len(faces)-2*len(f)]),
  dict(source=spec['source'],source_key=x['key'],method='closed trial footprint and top with inferred slab thickness',
  group_names={1:'trial_deck',2:'underside',3:'fascia'},thickness_m=thickness,
  original_faces=len(f),shift_z=shift,terrain_reference='local_tin',axis=u,assembly=p))
 # Two independently removable inferred columns, equally spaced along the measured span.
 for i,j in enumerate([1/3,2/3],1):
  c=center+u*(lo+j*(hi-lo))
  line=sh.LineString([c-5*normal,c+5*normal])
  xy=np.array(footprint.intersection(line).centroid.coords[0])
  rad=.13;poly=circle(xy,rad,12)
  top=V[f+n];h=H.query(xy)
  start=float(h['z'])-(.15 if str(h['mat'])=='water' else .02)
  lower,ix=prism(poly,-start-4.,-start)
  # Minimum soffit ordinate in the actual cross-section via triangle clipping.
  disk=lower[ix];plane=disk[np.abs(np.cross(disk[:,1]-disk[:,0],disk[:,2]-disk[:,0])[:,2])>1.e-8].copy()
  plane[:,:,2]=0.;plane=plane[np.cross(plane[:,1]-plane[:,0],plane[:,2]-plane[:,0])[:,2]>0]
  end=gap(top,plane)-.001
  assert .15<end-start<5.
  vp,fp=prism(poly,start,end)
  assert not hit(vp[fp],V[faces])
  m=p+'_P'+str(i)
  z=verify(vp,fp);verify(vp.astype('f'),fp)
  result['piers'].append(dict(oid=m,xy=xy,radius=rad,start=start,end=end,support=h,physical=z))
  exchange.put(root,s,m,'pier',vp,fp,'concrete','inferred',1,dict(source=p,parent=p,assembly=p,
     method='inferred third-span column, no submerged survey',axis_position=j,radius_m=rad,group_names={1:'pier'}))
 dump(root.parent/'qa'/(s+'_bridge.json'),result)
 print(s,p,'deck',round(gap_all,4),round(gap_inner,4),'lift',shift,'columns',[q['xy'].tolist()for q in result['piers']])
if __name__=='__main__':
 for x in load('bridges.json'):make(x,Path(sys.argv[1]) if len(sys.argv)>1 else OUT)
