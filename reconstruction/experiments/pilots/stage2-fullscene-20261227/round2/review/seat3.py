from core import *
import sys,trimesh as tm
from curate import cgal
from contact import Terrain
from isolated_ground import run
from scipy.spatial import cKDTree
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R/'library/vendor'),str(R/'fixtures')]
import seat_mold as fit

def valid(z):return z['valid']and z['closed'] and not z['intersect']
def withhold(out):
 # Uniqueness evidence, not a ground-truth duplicate label. A nearby second
 # solution must provide at least one non-nested camera detection of its own.
 def rank(x):return (-len(set(x['cameras'])),float(x['evidence']['residual_m']),x['id'])
 placed=[];pending=[];others=[]
 for item in out['extras']:
  (pending if item['kind'] in ('lamp','pole') else others).append(item)
 for x in sorted(pending,key=rank):
  for y in placed:
   d=float(np.linalg.norm(np.subtract(x['xy'],y['xy'])))
   if d>1.6:continue
   shared={};ref={a['name']:a for a in y['evidence']['supports']}
   for a in x['evidence']['supports']:
    k=a['name']
    if k not in ref:continue
    u=np.asarray(a['bounds']);v=np.asarray(ref[k]['bounds']);inter=float(np.prod(np.maximum(np.minimum(u[2:],v[2:])-np.maximum(u[:2],v[:2]),0)));frac=inter/max(1.,float(min(np.prod(u[2:]-u[:2]),np.prod(v[2:]-v[:2]))))
    if frac>=.70:shared[k]=frac
   if len(shared)>=2 and set(shared)==set(x['cameras']):
    out['reject'].append(dict(id=x['id'],kind=x['kind'],why='no independent pole support: candidate boxes nested in neighbouring solution',shared=shared,distance=d,kept=y['id'],source_hash=x['evidence']['old_digest']));break
  else:placed.append(x)
 out['extras']=sorted(others+placed,key=lambda x:x['id'])
 out['uniqueness_rule']='All supporting frames overlap one higher-ranked neighbour (>=2 views); overlap/min box area >=0.70 and distance<=1.60 m. Defer evidence rather than assert duplicate.'

def process(s,archive):
 source=R/'fixtures/out'/s;src=load(source/'patch.json');dest=archive/s;dest.mkdir(parents=True,exist_ok=False);out=dict(site=s,extras=[],reject=[],source=sha(source/'patch.json'));terrain=R/'ground_b/candidate'/s;d=dest/'reference';run(P/'revision2/takeover_r5/release/extracted'/s/'stage2',terrain,d);rt=d/'rt';md=load(rt/'manifest.json');H=Terrain(rt,md['terrain']);out['terrain']=md['terrain']['xyz_sha256']
 def ground(p):
  a=np.asarray(p);z=H.points(a.reshape(-1,2));req(np.isfinite(z).all(),'no support at placement');return float(z[0]) if a.ndim==1 else z
 for x in src['extras']:
  k=x['kind'];e=x['evidence'];old=np.asarray(x['feet_xyz']);req(sha(source/x['mesh'])==e['mesh_sha']and sha(source/x['rt_mesh'])==e['rt_sha'],'source drift')
  try:
   v,f,u,g,feet,meta=fit.assemble(e,ground);v=v.copy();u=u.copy();req(abs(v[:,2].max()-np.load(source/x['mesh'])['v'][:,2].max())<.25,'height conflict after terrain re-fit');req(len(feet)==len(old),'change of foot roster');dz=feet[:,2]-ground(feet[:,:2]);req(np.max(abs(dz))<.095,'support_step');support=ground(feet[:,:2]);dshift=feet[:,2]-old[:,2];req(abs(dshift).max()<=.25,'unsupported height shift')
   # Fit the bottom 12 cm of bench supports separately; the seat and silhouette stay rigid.
   if k=='bench':
    for a in (v,u):
     j=cKDTree(feet[:,:2]).query(a[:,:2])[1];z0=a[:,2].min();req(len(set(j[a[:,2]-z0<.03]))>=2,'missing seat feet')
     for h in np.unique(j):
      pick=j==h;bottom=a[pick,2].min();req(bottom-z0<.04,'no leg');a[pick,2]+=(support[h]-bottom)*np.clip((.13-(a[pick,2]-bottom))/.105,0.,1.)
    feet[:,2]=support
   # Check each real display support on its own projected terrain location, not the cached input elevation.
   gaps=[];contact=[]
   for h,p in enumerate(feet):
    disk=np.linalg.norm(v[:,:2]-p[:2],axis=1)<(.2 if k in ('lamp','pole') else .089)
    req(disk.any(),'missing foot vertices');b0=v[disk];foot=b0[b0[:,2]<b0[:,2].min()+.025];gap=(foot[:,2]-ground(foot[:,:2]));j=np.argmin(gap);gaps.append(gap[j]);contact.append(foot[j].tolist())
   gaps=np.asarray(gaps);req(abs(gaps).max()<.09,'base conflict');
   if k in ('lamp','pole'):
    v[:,2]-=gaps[0];u[:,2]-=gaps[0];feet[:,2]-=gaps[0]
   else:
    for a in (u,v):
     j=cKDTree(feet[:,:2]).query(a[:,:2])[1];a[:,2]-=gaps[j]*np.clip((.12-(a[:,2]-feet[j,2]))/.09,0.,1.)
    feet[:,2]-=gaps
   v=v.astype('f4');u=u.astype('f4');err=[]
   for i,p in enumerate(feet):
    a=v[np.linalg.norm(v[:,:2]-p[:2],axis=1)<(.2 if k in ('lamp','pole')else .089)];a=a[a[:,2]<a[:,2].min()+.025];err.append(float((a[:,2]-ground(a[:,:2])).min()))
   req(max(map(abs,err))<.005,'unseated toe');rv=cgal(u,g);dv=cgal(v,f);req(valid(rv),'RT topology '+str(rv));req(valid(dv),'display topology '+str(dv));req(tm.Trimesh(v,f,process=False).is_volume,'orientation');
   for a,b,path in [(v,f,x['mesh']),(u,g,x['rt_mesh'])]:np.savez_compressed(dest/path,v=a,f=b.astype('i4'))
   e.update(old_digest=e['mesh_sha'],support_grid=out['terrain'],fit=meta,prior_feet=old,raw_to_fitted_dz=feet[:,2]-old[:,2],local_gap_m=err,contact_recovered=True,display_check=dv,rt_check=rv,mesh_sha=sha(dest/x['mesh']),rt_sha=sha(dest/x['rt_mesh']),faces=len(f),rt_faces=len(g));x.update(feet_xyz=feet,contact_xy=feet[:,:2],ground_z=ground(np.asarray(x['xy'])),topology='open_template');out['extras'].append(x)
  except ValueError as exc:out['reject'].append(dict(id=x['id'],kind=k,why=str(exc),source_hash=e['mesh_sha']))
 from collections import Counter
 withhold(out)
 save(dest/'patch.json',out);print(s,len(out['extras']),Counter(t['why'] for t in out['reject']),flush=True)
if __name__=='__main__':
 for s in sys.argv[2:]or sites:process(s,Path(sys.argv[1]))