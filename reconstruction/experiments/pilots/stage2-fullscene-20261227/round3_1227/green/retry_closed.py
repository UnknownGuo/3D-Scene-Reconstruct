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
  for a in (v,u):
   j=cKDTree(feet[:,:2]).query(a[:,:2])[1];z0=a[:,2].min();req(len(set(j[a[:,2]-z0<.03]))>=2,'missing seat feet')
   for h in np.unique(j):
    pick=j==h;bottom=a[pick,2].min();req(bottom-z0<.04,'no leg');a[pick,2]+=(support[h]-bottom)*np.clip((.13-(a[pick,2]-bottom))/.105,0.,1.)
  feet[:,2]=support
  def toe(v,p):
   a=v[np.linalg.norm(v[:,:2]-p[:2],axis=1)<.089];req(len(a)>0,'missing foot vertices');a=a[a[:,2]<a[:,2].min()+.025];return float((a[:,2]-ground(a[:,:2])).min())
  gaps=np.array([toe(v,p) for p in feet]);req(abs(gaps).max()<.09,'base conflict')
  for a in (u,v):
   j=cKDTree(feet[:,:2]).query(a[:,:2])[1];a[:,2]-=gaps[j]*np.clip((.12-(a[:,2]-feet[j,2]))/.09,0.,1.)
  feet[:,2]-=gaps;v=v.astype('f4');u=u.astype('f4');rec['max_gap']=max(abs(toe(v,p)) for p in feet);req(rec['max_gap']<.005,'unseated toe')
  rv=cgal(u,g);dv=cgal(v,f);rec.update(rt_check=rv,display_check=dv);req(rv==dv==dict(valid=True,closed=True,intersect=False),'failed_CGAL');req(tm.Trimesh(v,f,process=False).is_volume,'orientation')
  rec['min_all_vertices_gap']=float((v[:,2]-ground(v[:,:2])).min());req(rec['min_all_vertices_gap']>-.005,'terrain_intersection')
  for name,xyz,tri in [('display',v,f),('rt',u,g)]:
   p=G/('seat_candidate_'+name+'.npz');np.savez_compressed(p,v=xyz,f=tri.astype('i4'));rec[name+'_sha']=sha(p)
  rec['reason']='eligible_display_candidate';rec['feet']=feet;rec['evidence']=c
 except ValueError as e:rec['reason']=str(e)
save(G/'retry_closed.json',out)
