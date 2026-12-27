from support import *
from reference import pairhits
import argparse
def orientation(orig,grade):
 yaw=orig[:2,0].copy();yaw/=np.linalg.norm(yaw)
 z=np.r_[-grade,1.]
 z/=np.linalg.norm(z)
 x=np.r_[yaw,yaw@grade]
 x/=np.linalg.norm(x)
 y=np.cross(z,x)
 return np.column_stack([x,y,z])*np.sqrt(sq(orig[:3,:3].T))
@lru_cache(None)
def get(name):
 parts=template(name);c=contacts(name)
 return parts,c
def vertical(M,d):
 a=M.copy();a[2,3]+=float(d);return a
def boundgrade(g):
 n=np.linalg.norm(g)
 return g*min(1.,.23/max(n,1.e-12))
def tire_gaps(H,M,parts):
 return np.array([H.local(world(v,M)[f]) for v,f in parts[1:]])
def proposal(t,M,H,offset):
 parts,c=get(t);tracked=t=='tracked'
 guess=M.copy();guess[:2,3]+=offset
 pts=world(c,guess)
 z=H(pts[:,:2])
 if not np.isfinite(z).all():return
 D=np.column_stack((pts[:,:2]-guess[:2,3],np.ones(4)))
 grade=np.linalg.lstsq(D,z,rcond=None)[0][:2]
 grade=boundgrade(grade);guess[2,3]=z.mean()
 if tracked:return tracked_pose(M,guess,grade,H,parts,c)
 # Solve pitch, roll and lift from the complete tyre/terrain triangle pairs.
 for rep in range(4):
  guess[:3,:3]=orientation(M,grade)
  d=tire_gaps(H,guess,parts)
  if not np.isfinite(d).all() or max(abs(d))>1000:return
  pts=world(c,guess);ground=H(pts[:,:2])
  if not np.isfinite(ground).all():return
  delta=pts[:,2]-ground
  if rep==3:break
  x=pts[:,:2]-guess[:2,3]
  q=np.linalg.lstsq(np.c_[x,np.ones(4)],-d,rcond=None)[0]
  if max(abs(q[:2]))<.0005:break
  grade=boundgrade(grade+q[:2])
 q=delta-d
 # Small positive safety gap, allow up to 5 cm other-wheel residual on uneven pavement.
 low=.004-d
 high=np.minimum(.047-d,.057-delta)
 high=np.maximum(low,high)
 lift=float(np.max(low))
 v,f=parts[0]
 floor=H.local(world(v,guess)[f])
 lift=max(lift,.004-floor)
 adjust=np.minimum(high,lift)
 body=vertical(guess,lift)
 mats=[body]+[vertical(guess,a) for a in adjust]
 # Springs may extend only; avoid compressing the wheel into a fixed arch.
 for j in range(6):
  tri=world(v,mats[0])[f]
  if not any(hit(tri,world(v0,T)[f0]) for (v0,f0),T in zip(parts[1:],mats[1:])):break
  mats[0]=vertical(mats[0],.01)
 return mats,grade
def tracked_pose(M,guess,grade,H,parts,c):
 # Left and right continuous track belts. Match pitch to contacts within each quarter.
 guess[:3,:3]=orientation(M,grade)
 mats=[];lift=-1.e9
 for i,(v,f) in enumerate(parts[1:]):
  T=guess.copy()
  cg=v.mean(0);axis=T[:2,0]/np.linalg.norm(T[:2,0])
  rail=grade.copy()
  for _ in range(4):
   T[:3,:3]=orientation(M,rail);T[:2,3]=guess[:2,3]+(guess[:2,:3]-T[:2,:3])@cg
   values=track_gaps(T,v,H)
   if not np.isfinite(values).all():return
   rail=boundgrade(rail-axis*(values[1]-values[0])/(np.ptp(v[:,0])*np.linalg.norm(T[:2,0])*.84))
  d=H.local(world(v,T)[f]);T[2,3]+=.004-d
  lift=max(lift,(world(v,T)[:,2]-world(v,guess)[:,2]).max());mats.append(T)
 v,f=parts[0];lift=max(lift+.003,.004-H.local(world(v,guess)[f]))
 return [vertical(guess,lift),*mats],grade
def track_gaps(T,v,H):
 lo=v.min(0);hi=v.max(0);w=hi[0]-lo[0]
 result=[]
 for a,b in [(0.,.24),(.76,1.)]:
  p=np.array([[lo[0]+w*u,y,lo[2]] for u,y in [(a,lo[1]),(b,lo[1]),(b,hi[1]),(a,hi[1])]])
  result.append(H.local(world(p,T)[[[0,1,2],[0,2,3]]]))
 return np.array(result)
def trial(t,M,H,offset,walls,others,k):
 p=proposal(t,M,H,offset)
 if p is None:return
 mats,grade=p
 parts,c=get(t);placed=[(world(v,B),f) for (v,f),B in zip(parts,mats)]
 v,f=stack(placed);T=v[f]
 g=H.local(placed[0][0][placed[0][1]])
 hits=walls.overlaps(T)
 pairs=others.overlaps(T,[k])
 if t=='tracked':
  gaps=np.concatenate([track_gaps(B,x[0],H) for x,B in zip(parts[1:],mats[1:])])
  c=c.copy();c[:,2]=parts[1][0][:,2].min()
  pts=np.array([world(u,mats[1+i//2]) for i,u in enumerate(c)])
 else:
  gaps=np.array([H.local(v[f]) for v,f in placed[1:]])
  pts=np.array([world(u,B) for u,B in zip(c,mats[1:])])
 h=H.query(pts[:,:2])
 nominal=pts[:,2]-h['z']
 if not np.isfinite(nominal).all() or not np.isfinite(gaps).all():return
 if t!='tracked':
  body_wheel=float(np.max([mats[0][2,3]-a[2,3] for a in mats[1:]]))
 else:
  body_wheel=float(np.max([abs(mats[0][2,3]-a[2,3]) for a in mats[1:]]))
 issues=[]
 if hits:issues.append('wall')
 if pairs:issues.append('another_vehicle')
 if g<.0005:issues.append('chassis_terrain')
 if min(gaps)<0 or max(gaps)>.060:issues.append('tire_gap')
 if np.max(abs(nominal))>.060:issues.append('nominal_gap')
 if body_wheel>.095:issues.append('extension_over_95mm_review')
 if float(np.linalg.norm(grade))>.22:issues.append('steep_grade_review')
 q=dict(kind=t,offset_m=offset,grade=grade,shift_z=float(mats[0][2,3]-M[2,3]),body_gap_m=g,
        suspension_m=body_wheel,contacts=pts,ground=h,gap_m=gaps,nominal_gap_m=nominal,
        walls=hits,other_cars=pairs,issues=issues,method='two continuous tracks' if t=='tracked' else 'four tyre surface clearances')
 return q,placed,mats
def objective(y):
 q=y[0]
 return (int(bool(q['walls'] or q['other_cars'])),len(q['issues']),
         np.linalg.norm(q['offset_m'])+max(0,np.max(abs(q['nominal_gap_m']))-.06)*3+q['suspension_m'])
def solve(s,root,rescue=False,record=True):
 h=Surface(s,os.environ.get("SURFACE"));walls=obstacles(s)
 d,z=raw(s)
 cars=rows(d,'V');refs={};base={};result={}
 for x in cars:
  k=oid(x);M=original(x,z,'matrix').astype(float);base[k]=M
  v,f=stack(get(tag(x))[0]);refs[k]=(world(v,M),f)
 others=Context(refs)
 for x in cars:
  k=oid(x);m=base[k];t=tag(x)
  y=trial(t,m,h,np.zeros(2),walls,others,k)
  if rescue and (not y or y[0]['issues']):
   for rad in [.075,.15,.20,.25,.275,.30,.325,.35,.40,.45,.55,.65]:
    src=[y] if y else []
    yaw=np.arctan2(m[1,0],m[0,0])
    for a in np.r_[yaw+np.pi*np.arange(4)/2,2*np.pi*np.arange(8)/8]:
     r=trial(t,m,h,np.array([np.cos(a),np.sin(a)])*rad,walls,others,k)
     if r:src.append(r)
    if src:y=min(src,key=objective)
    if y and not y[0]['issues']:break
  if not y:
   result[k]=dict(kind=t,issues=['no_surface']);continue
  q,pieces,mats=y
  vh,fh=stack(pieces);q['physical']=verify(vh,fh,False)
  q['world_f32']=verify(vh.astype('f'),fh,False)
  if q['physical']['cgal']:q['issues'].append('not_two_manifold')
  if q['world_f32']['cgal']:q['issues'].append('float32_review')
  q['transform']=mats;q['original_transform']=m
  q['ids']=[]
  for i,((v,f),T) in enumerate(zip(pieces,mats)):
   suffix='Track' if t=='tracked' else 'W'
   n=k+'_'+suffix+str(i) if i else k
   q['ids'].append(n)
   if record:
    part='body' if i==0 else ('continuous_track' if t=='tracked' else 'wheel')
    props=provenance(x);props.update(parent=k if i else None,assembly=k,template=t,
      method='shared repaired shell and terrain-constrained rigid contact',part=part,part_index=i,group_names={i+1:part},
      transform_source='suspension' if i else 'ground-plane fit',qa_issues=q['issues'],evidence_scope='legacy source inferred')
    exchange.put(root,s,n,'vehicle',v,f,'metal' if i==0 else 'rubber','inferred',i+1,props,T,'Vehicle_'+t+'_P'+str(i))
  refs[k]=(vh,fh)
  if any(q['offset_m']):others=Context(refs)
  result[k]=q
 z.close()
 pairs=pairhits({k:v[f] for k,(v,f) in refs.items()})
 summary=dict(n=len(result),wheeled=sum(x['kind']!='tracked' for x in result.values()),
  tracked=sum(x['kind']=='tracked' for x in result.values()),parts=sum(len(x.get('ids',[])) for x in result.values()),
  source=dict(terrain_sha=h.version,scene_sha=d['sha256'],library_sha=sha(lib/'manifest.json')),car_pairs=pairs,
  problem_counts=Counter(e for q in result.values() for e in q['issues']),problem_ids=[k for k,q in result.items() if q['issues']])
 print(s,'vehicles',summary['n'],'parts',summary['parts'],'failures',summary['problem_counts'],'pairs',pairs,flush=True)
 dump(root.parent/'qa'/(s+'_cars.json'),dict(summary=summary,cars=result))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=OUT)
 p.add_argument('--rescue',action='store_true');p.add_argument('--no-mesh',action='store_true');p.add_argument('sites',nargs='*')
 a=p.parse_args()
 for s in a.sites or SITES:solve(s,a.root,a.rescue,not a.no_mesh)
