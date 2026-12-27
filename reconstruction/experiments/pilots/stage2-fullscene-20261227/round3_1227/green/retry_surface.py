"""Apply original seat5 toe, deformation, CGAL gates on the remeasured D5 ground. Modeling masks only."""
import sys,json,numpy as np,trimesh as tm
from scipy.spatial import cKDTree
from pathlib import Path
from shapely.geometry import MultiPoint
G=Path(__file__).resolve().parent;R=G.parents[1]/'round2';F=R/'fixtures'
sys.path[:0]=[str(F),str(R/'src'),str(R.parent/'assets')]
import seat_mold as fit,deliver_fx as D
from core import req,load,save,sha
from contact import Terrain
from curate import cgal
site='plymouth';rt=R/'assembled_d5'/site/'rt';md=load(rt/'manifest.json');H=Terrain(rt,md['terrain']);sc=D.Scene(site);cams=D.geometry(site);out=[]
def ground(x):
 a=np.asarray(x);z=H.points(a.reshape(-1,2));req(np.isfinite(z).all(),'missing_ground');return z if a.ndim>1 else float(z[0])
frames={r['key']:r for p in sorted((F/'pred').glob('part*.jsonl')) for r in map(json.loads,p.read_bytes().splitlines()) if r['site']==site and r['role']=='modeling'}
registered=[]
for x in load(R/'seat_v5'/site/'patch.json')['extras']:
 registered.append(MultiPoint(np.load(R/'seat_v5'/site/x['mesh'])['v'][:,:2]).convex_hull.buffer(.49 if x['kind'] in ('lamp','pole') else .075))
for r in load(F/'out'/site/'fallback.json')['failed_fits']:
 if r['reason']!='support_step':continue
 c=r['candidate'];c['xy']=np.asarray(c['xy']);c['axis']=np.asarray(c['axis'])
 try:v,f,u,g,feet,meta=fit.assemble(c,ground)
 except ValueError as exc:
  assert str(exc)=='support_step';continue
 rec=dict(site=site,views=len(c['supports']),angle_deg=c['angle_deg'],template=meta,prior_reject=r['reason'],source_sha=sha(F/'out'/site/'fallback.json'));out.append(rec)
 try:
  projection=D.measure(c,cams,ground,frames);good=sum(t['inlier'] for t in projection);rec['projection_inliers']=good;req(good>=2 and good>=.67*len(projection)-.01,'reprojection_conflict')
  contact=D.contact_depth(cams,c,feet);rec['views_per_foot']=list(map(len,contact));req(min(rec['views_per_foot'])>=2,'insufficient_depth');D.safety(sc,c,feet,v,registered,contact)
  old_z=np.median(sc.ground(feet[:,:2]));support=ground(feet[:,:2]);rec['prior_ground_shift_m']=float(abs(feet[:,2]-old_z).max());req(rec['prior_ground_shift_m']<=.25,'unsupported height shift')
  v=v.copy();u=u.copy();k='bench';rec['step']=np.max(np.abs(feet[:,2]-support));req(rec['step']<.095,'support_step')
  # Continuous terrain-following vertical map on lower leg only: leave x/y and deck untouched.
  def toe(v,p):
   a=v[np.linalg.norm(v[:,:2]-p[:2],axis=1)<.089];req(len(a)>0,'missing foot vertices');a=a[a[:,2]<a[:,2].min()+.025];return float((a[:,2]-ground(a[:,:2])).min())
  for a in (v,u):
   z0=a[:,2].min();dz=a[:,2]-z0;j=cKDTree(feet[:,:2]).query(a[:,:2])[1];req(len(set(j[dz<.03]))>=2,'missing seat feet')
   target=ground(a[:,:2]);w=np.clip((.24-dz)/.21,0.,1.);shift=target-z0
   req(np.max(abs(shift[w>0]))<.20,'leg_displacement')
   a[:,2]+=w*shift
  feet[:,2]=support;gaps=np.array([toe(v,p) for p in feet]);req(abs(gaps).max()<.09,'base conflict')
  # Constrain the *whole* projected footprint. Each crossing raises the incident triangle,
  # not every leg. Verify on the final float32 mesh and reject a fold or an unseated toe.
  for a,tri in ((v,f),(u,g)):
   a[:]=a.astype('f4');limit=a[:,2].min()+.24
   for iteration in range(4):
    print(len(tri),iteration,H.local(a[tri]));
    if H.local(a[tri])>=0:break
    lift=np.zeros(len(a))
    for face in tri[a[tri,2].min(1)<limit]:
     gap=H.local(a[face][None])
     if gap<0:lift[face]=np.maximum(lift[face],.0001-gap)
    print('max lift',lift.max());a[:,2]+=lift;a[:]=a.astype('f4')
   req(0<=H.local(a[tri])<.005,'full support footprint')
  v=v.astype('f4');u=u.astype('f4');rec['max_gap']=max(abs(toe(v,p)) for p in feet);req(rec['max_gap']<.005,'unseated toe')
  rv=cgal(u,g);dv=cgal(v,f);rec.update(rt_check=rv,display_check=dv);req(rv==dv==dict(valid=True,closed=True,intersect=False),'failed_CGAL');req(tm.Trimesh(v,f,process=False).is_volume,'orientation')
  rec['min_all_vertices_gap']=float((v[:,2]-ground(v[:,:2])).min());req(rec['min_all_vertices_gap']>-.005,'terrain_intersection')
  for name,xyz,tri in [('display',v,f),('rt',u,g)]:
   p=G/('surface_candidate_'+name+'.npz');np.savez_compressed(p,v=xyz,f=tri.astype('i4'));rec[name+'_sha']=sha(p)
  rec['reason']='eligible_display_candidate';rec['feet']=feet;rec['evidence']=c
 except ValueError as e:rec['reason']=str(e)
save(G/'retry_surface.json',out)