from core import *
import numpy as np,sys,shutil
from rtmodel import FACETS,digest,stats_of_area,storemesh,validate_xml
from fork_ground import evidence
from pathlib import Path
X=Path(__file__).resolve().parents[1]
def measure(v,f):
 t=v[f].astype('f8');u=np.stack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]],axis=1).reshape(-1,2);_,c=np.unique(np.sort(u,axis=1),axis=0,return_counts=True);assert c.min()==c.max()==2 and len(np.unique(u,axis=0))==len(u);vol=float(np.sum(t[:,0]*np.cross(t[:,1],t[:,2]))/6.);assert vol>0;return dict(open_edges=0,non_manifold_edges=0,repeated_direction=0,signed_volume_m3=vol)
def build(s,folder):
 d=X/folder/s;parent=X/'joined8'/s;g=load(d/'geometry.json');assert not g['bad'] and g['src']==sha(X/'join/pairmesh11.py')and g['display']==sha(d/'model.blend')==sha(X/'built11'/s/'model.blend');sel=g['selected'];entries={}
 for k,kind in sel.items():
  p=d/'pair'/(k+'.npz');assert g['receipts'][k]['valid'] and sha(p)==g['receipts'][k]['hash'];a=np.load(p);v=a['v'];f=a['f'];entries[k]=(v,f,measure(v,f),sha(p))
 oldz=load(parent/'delta.json');newz=load(d/'delta.json');assert all(newz[k]==oldz[k]for k in oldz if k not in ('scripts','lamp'));assert load(parent/'verified.json')['shells']==load(d/'verified.json')['shells'];assert g['receipts']==load(X/'matched9'/s/'geometry.json')['receipts'];assert sha(d/'proxy.json')==sha(parent/'proxy.json')
 for scope in ('rt','welded/rt'):
  welded=scope=='welded/rt';plan=parent/'patches'/('uniform.json' if welded else 'plan.json');desc='welded reference' if welded else 'native split';assert load((parent/scope).parent/'display.json')['sources']==[[str(plan),sha(plan)]]
  old=parent/scope;new=d/scope;assert not new.exists();m=load(old/'manifest.json');assert sha(old/'faces.bin')==m['face_hash'];bank=np.memmap(old/'faces.bin',dtype=FACETS,mode='r');shutil.copytree(old,new,ignore=shutil.ignore_patterns('meshes','faces.bin','manifest.json','__pycache__','*.pyc'));(new/'meshes').mkdir();cursor=0;swaps=set()
  with (new/'faces.bin').open('xb') as log:
   for o in m['objects']:
    k=o['id'];i=o['face_start'];buf=bank[i:i+o['faces']];assert digest(buf)==o['face_labels_sha256'];o['face_start']=cursor;dest=new/o['mesh']
    if k not in sel:shutil.copyfile(old/o['mesh'],dest)
    else:
     v,f,solid,h=entries[k];assert o['kind']==sel[k] and np.all(buf==buf[0]) and buf[0]['evidence']==1 and o['entity']==k;buf=np.repeat(buf[:1],len(f));area=stats_of_area(v,f);assert np.all(area>0);data=storemesh(dest,v,f);o.update(data,bbox_m=[v.min(0).tolist(),v.max(0).tolist()],face_labels_sha256=digest(buf),surface_m2=float(area.sum()),assembly='inferred',evidence=evidence(area,buf['evidence'],m['source_labels']));e=m['entities'][k];e.update(assembly='inferred',bbox_m=o['bbox_m'],solid=solid,vertices=len(v),faces=len(f),source_hash=h,evidence=o['evidence']);e['meta'].update(method='R3: directly exported closed display mesh in the tested lighting corridor',registered_source=sha(d/'geometry.json'),topology='closed');swaps.add(k)
    buf.tofile(log);cursor+=len(buf)
  assert swaps==set(sel);box=np.array([o['bbox_m']for o in m['objects']]);m.update(face_hash=sha(new/'faces.bin'),face_count=cursor,faces=cursor,bbox_m=[box[:,0].min(0).tolist(),box[:,1].max(0).tolist()],aligned_from=sha(old/'manifest.json'),acceptance='HOLD: '+desc+'; 152 local fixture and crown exchanges only; RF not accepted.');m['bundle']=dict(display=sha(d/'model.blend'),delta=sha(d/'delta.json'),proxy=sha(d/'proxy.json'),patch=sha(plan),candidate=True,r3='native11: '+desc+' / local lamp & crown corridor only',paired=sha(d/'geometry.json'),producer=sha(__file__));validate_xml(new,m['objects']);save(new/'manifest.json',m);opts=load(old.parent/'load_options.json');opts.update(manifest_sha256=sha(new/'manifest.json'));save(new.parent/'load_options.json',opts);shutil.copyfile(old.parent/'display.json',new.parent/'display.json');print('PAIRED-RT',s,scope,len(swaps),cursor,flush=True)
for s in sys.argv[2:]:build(s,sys.argv[1])