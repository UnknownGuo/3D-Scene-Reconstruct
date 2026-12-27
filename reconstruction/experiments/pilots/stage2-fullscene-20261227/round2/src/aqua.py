"""Bind coherent colour zones only where the actual exported RT water triangles cover the full region."""
import sys,shutil,shapely as sh
from core import *
from rtmodel import readmesh
R=Path(__file__).resolve().parents[1]
def allowed(row):
 return row.get('state')=='decision'and row.get('answer')in {'shoal','floating_vegetation'}
def bind(rt,dest):
 m=load(rt/'manifest.json');site=m['site'];d=R/'water/out'/site;qa=load(d/'audit.json');dec=load(R/'private/decisions/ledger.json');pending={x['id']:x for x in dec['queue'] if x['site']==site and x['reason']=='surface'};dest.mkdir(parents=True,exist_ok=False);out=dict(site=site,extras=[],rejected=[],source_sha=sha(d/'audit.json'),rt_sha=sha(rt/'manifest.json'))
 for x in qa['patches']:
  key=x['id'];record=pending[key];p=d/x['mesh'];a=np.load(p);v=a['v'].astype('f4');f=a['f'];surf=sh.union_all(sh.polygons(v[f,:2]));lo=surf.bounds[:2];hi=surf.bounds[2:];water=[]
  req(surf.is_valid and surf.area>0 and np.all(np.isfinite(v)) and np.max(abs(v[:,2].astype(float)-x['water_z']-.003))<1e-5,'invalid orthometric decal')
  for t in m['objects']:
   if t['kind']!='terrain' or t['material']!='water':continue
   y,g=readmesh(rt/t['mesh']);xyz=y[g];idx=(abs(xyz[:,:,2]-x['water_z'])<.001).all(1)&(xyz[:,:,:2].max(1)>=lo).all(1)&(xyz[:,:,:2].min(1)<=hi).all(1);water.extend(sh.polygons(xyz[idx,:,:2]))
  covered=surf.intersection(sh.union_all(water)).area/surf.area;answer=record.get('answer');proof=dict(status='inferred_spectral_only',confirmed_semantic=None,hypothesis=x['kind'],min_votes=x['views_min'],cells=x['cells'],depth_two=x['depth_two'],decision=record['state'],request_hash=record['key'],support_area_fraction=covered,area_m2=surf.area,display_offset_m=.003)
  if covered<1-1.e-6 or x['depth_two']!=x['cells'] or x['views_min']<3 or not (allowed(record) or (record['state']=='pending_exact_model' and answer is None and key in pending)):
   out['rejected'].append(dict(id=key,reason='not wholly on multi-view backed water, or disputed',evidence=proof));continue
  proof.update(semantic_promoted=allowed(record),water_z=x['water_z'],display_only=not allowed(record),semantic_answer=answer if allowed(record) else None)
  shutil.copyfile(p,dest/p.name);out['extras'].append(dict(id=key,kind='water_tone',material='water',mesh=p.name,rt_omit=True,evidence=proof,topology='visual_decal'))
 save(dest/'patch.json',out);print(site,'water tone only',len(out['extras']),len(out['rejected']),flush=True)
if __name__=='__main__':bind(*map(Path,sys.argv[1:]))
