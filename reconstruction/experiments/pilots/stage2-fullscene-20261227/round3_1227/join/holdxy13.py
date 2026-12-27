from core import *
import numpy as np,sys,shutil
from rtmodel import FACETS,digest,stats_of_area,storemesh,validate_xml
from fork_ground import evidence
from pathlib import Path
X=Path(__file__).resolve().parents[1]
def measure(v,f):
 t=v[f].astype('f8');u=np.stack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]],axis=1).reshape(-1,2);_,c=np.unique(np.sort(u,axis=1),axis=0,return_counts=True);assert c.min()==c.max()==2 and len(np.unique(u,axis=0))==len(u);vol=float(np.sum(t[:,0]*np.cross(t[:,1],t[:,2]))/6.);assert vol>0;return dict(open_edges=0,non_manifold_edges=0,repeated_direction=0,signed_volume_m3=vol)
from rtmodel import readmesh
s=sys.argv[1];d=X/'stem13'/s;z=np.load(d/'cold.npz');link=d/'verdict.json';t=load(link);p=X/'native11'/s;assert t['export']==sha(d/'cold.npz') and t['blend']==sha(d/'model.blend') and t['base']==sha(p/'model.blend') and t['plan']==sha(X/'stemstudy12/fit13.json');assert t['code']==sha(X/'checks/apply13.py')
for key in ['delta.json','proxy.json','geometry.json']:
 path=d/key
 if not path.exists():shutil.copyfile(p/key,path)
 assert sha(path)==sha(p/key)
for scope in ['rt','welded/rt']:
 prev=p/scope;out=d/scope;assert not out.exists();m=load(prev/'manifest.json');v0={o['id']:o for o in m['objects']};stats={};keep={};bank=np.memmap(prev/'faces.bin',mode='r',dtype=FACETS)
 for k in t['samples']:
  b=v0[k];n=m['entities'][k];v=z['v'+k];f=z['f'+k];a,g=readmesh(prev/b['mesh']);assert np.array_equal(f,g)and len(v)==len(a);mask=a[:,2]==a[:,2].max();assert np.array_equal(mask,v[:,2]==v[:,2].max());w=a.copy();w[mask,2]=v[mask,2];v=w;keep[k]=v;assert np.array_equal(v[:,:2],a[:,:2])and np.array_equal(v[~mask],a[~mask]);extra=float(max(v[:,2])-max(a[:,2]));assert np.allclose(v[:,:2],a[:,:2],atol=.00005,rtol=0)and abs(min(v[:,2])-min(a[:,2]))<.00001;ss=measure(v,f);area=stats_of_area(v,f);j=b['face_start'];label=bank[j:j+len(f)];assert (label['evidence']==1).all()and b['kind']=='trunk';stats[k]=(ss,area,evidence(area,label['evidence'],m['source_labels']),extra)
 shutil.copytree(prev,out,ignore=shutil.ignore_patterns('manifest.json','__pycache__','*.pyc','meshes'));(out/'meshes').mkdir()
 for b in m['objects']:
  k=b['id'];file=out/b['mesh']
  if k not in stats:shutil.copyfile(prev/b['mesh'],file);continue
  v=keep[k];f=z['f'+k];n=m['entities'][k];ss,area,ev,extra=stats[k];b.update(storemesh(file,v,f),bbox_m=[v.min(0).tolist(),v.max(0).tolist()],surface_m2=float(area.sum()),assembly='inferred',evidence=ev);n.update(bbox_m=b['bbox_m'],solid=ss,assembly='inferred',source_hash=sha(d/'cold.npz'),evidence=ev);n['meta'].update(method='support ablation: exact display top height, unchanged RT XY and foot',top_extra_m=extra,registration=sha(link));
 m['bundle'].update(stem_map=sha(link),producer=sha(__file__),display=t['blend'],r3='stem13: local support trial from native11; paired and delta name the frozen parent inputs');m['acceptance']='HOLD. 75 stem contact diagnostic only. Crown conflicts and RF restrictions outstanding.';m['parent_support_source']=sha(prev/'manifest.json');validate_xml(out,m['objects']);save(out/'manifest.json',m);opt=load(prev.parent/'load_options.json');opt.update(manifest_sha256=sha(out/'manifest.json'));save(out.parent/'load_options.json',opt);shutil.copyfile(prev.parent/'display.json',out.parent/'display.json');print('COMBINED',scope,len(stats),flush=True)
