"""Isolated RT control: change only terrain positions using the signed R3 grid. No new obstacle or BD material claim."""
from core import *
from pathlib import Path
import shutil,sys,numpy as np
from rtmodel import readmesh,validate_xml,digest,stats_of_area,storemesh
from fork_ground import evidence
X=Path(__file__).resolve().parents[1]
def update(s,root):
 base=Path('assembled_d5',s,'rt');d=root/s/'rt';assert not d.exists() and not any(x.is_symlink()for x in base.rglob('*'));shutil.copytree(base,d,copy_function=shutil.copyfile,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 m=load(base/'manifest.json');p=X/'motion'/s;source=load(p/'metrics.json');assert sha(p/'interp.npz')==source['sha'] and sha(base.parent/'model.blend')==source['model'];t=np.load(p/'interp.npz');v=t['v'];terr=m['terrain'];old,f=readmesh(d/terr['file']);assert digest(old)==terr['xyz_sha256'] and digest(f)==terr['tri_sha256'];z=np.load(d/'topology/surface.npz');new=np.load(p/'Terrain.npz');assert np.array_equal(z['material'],new['mat']) and np.array_equal(z['evidence'],new['evidence']);assert not np.any((z['evidence']==0)&t['moved']);assert np.array_equal(new['v'],v)
 def meta(desc,a,b,codes):
  data=storemesh(d/desc.get('file',desc.get('mesh')),a,b);assert desc['tri_sha256']==data['tri_sha256'];area=stats_of_area(a,b);box=[a.min(0).tolist(),a.max(0).tolist()];desc.update(data,bbox_m=box,evidence=evidence(area,codes,m['source_labels']),surface_m2=float(area.sum()))
 meta(terr,v,f,z['evidence']);ent=m['entities']['Terrain'];ent.update(bbox_m=terr['bbox_m'],evidence=terr['evidence'],source_hash=sha(p/'Terrain.npz'),assembly='R3_lower_envelope');ent['meta'].update(method='One-sided inferred surface and XY rail fairing. Geometric trials only.',inferred_surface_mask='topology/inferred.npy');np.save(d/'topology/inferred.npy',t['moved'])
 for o in m['objects']:
  if o['kind']!='terrain':continue
  ix=z[o['id']+'_index'];ids=z[o['id']+'_faces'];u,b=readmesh(base/o['mesh']);assert np.array_equal(u,old[ix]) and np.array_equal(ix[b],f[ids]);meta(o,v[ix],b,z['evidence'][ids])
 bounds=np.array([o['bbox_m'] for o in m['objects']]);m['bbox_m']=[bounds[:,0].min(0).tolist(),bounds[:,1].max(0).tolist()];m['d5_trace']={k:m.pop(k)for k in ('ground_candidate_audit_sha256','display_receipt_sha','parent_manifest_sha256')};m.update(parent_manifest_sha256=sha(base/'manifest.json'),ground_candidate_audit_sha256=sha(p/'metrics.json'),inferred_sha=sha(d/'topology/inferred.npy'),acceptance=dict(verdict='HOLD',scope='D5 + R3 terrain only; not the integrated R3 display, no new lamps, objects, tree or material claims.'))
 validate_xml(d,m['objects']);save(d/'manifest.json',m);print('RT-CONTROL',s,m['object_count'],m['terrain']['faces'],sha(d/'manifest.json')[:14],flush=True)
if __name__=='__main__':
 for s in sys.argv[2:]:update(s,X/sys.argv[1])