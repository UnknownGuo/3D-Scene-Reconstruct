from core import *
import numpy as np,sys,collections
from pathlib import Path
from materialize import build,checked
from contact import Terrain,readmesh
from curate import cgal
X=Path(__file__).resolve().parents[1]
def process(s,folder):
 d=X/folder/s;old=Path('assembled_d5',s);source=d/'carrier/rt';dest=d/'rt';z=load(d/'delta.json');vfy=load(d/'verified.json');ap=X/'arch/approved'/(s+'.json');ar=load(ap);assert sha(ap)==z['arch']['plan_sha256'];assert vfy['model']==sha(d/'model.blend') and vfy['changes']==sha(d/'delta.json');assert sha(old/'display.json')==ar['display_sha'];show=load(old/'display.json');paths=d/'patches';paths.mkdir(exist_ok=False);extras=[];h=load(source/'manifest.json');parent={t['id']:t for t in h['objects']};lights={t['id']:t for t in z['lamp']['records']if t['changed']};evidence={};terms={}
 for f,k in show['sources']:assert sha(f)==k
 for row in show['assignments']:
  key=row['id'];fs=terms.setdefault(key,np.full(parent[key]['faces'],-1,'i4'));ids=row['faces'];assert np.all(fs[ids]==-1);fs[ids]=1
 assert all(np.all(u==1)for u in terms.values())
 update=collections.defaultdict(set)
 for t in z['arch']['changes']:
  ids=update[t['id']];assert not ids.intersection(t['faces']);ids.update(t['faces']);assert t['evidence']
 assignment=[]
 for row in show['assignments']:
  changed=update[row['id']];oldindices=row['faces'];row['faces']=[i for i in oldindices if i not in changed];assert row['material']=='concrete'or len(oldindices)==len(row['faces'])
  if len(row['faces'])!=len(oldindices):row['evidence']=dict(method='R3 retains D5 subset',prior=sha(old/'display.json'),tri_sha256=parent[row['id']]['tri_sha256'])
  if row['faces']:assignment.append(row)
 for row in z['arch']['changes']:
  row['evidence'].update(tri_sha256=parent[row['id']]['tri_sha256'],scope='inferred',approval=sha(ap));assignment.append(row)
 for item in show['extras']:
  if item['kind']=='water_tone':assert item.get('rt_omit');continue
  key=item['id'];ev=item['evidence'];
  for name in ('mesh','rt_mesh'):
   if item.get(name):assert sha(item[name])==item[name+'_sha']
  if key in lights or item['kind']=='bench':
   w,f=checked(item['rt_mesh']);u=w.copy()
   if key in lights:
    q=lights[key];foot=np.array(q['foot_world']);sc=ev['fit']['scale'];start=foot[2]+1.05*sc;end=w[:,2].max()-1.52*sc;assert end>start;shift=np.clip((w[:,2].astype(float)-start)/(end-start),0,1)[:,None]*q['offset_m']*np.asarray(q['road']['normal']);u[:,:2]+=shift;assert np.array_equal(u[:,2],w[:,2])and np.array_equal(u[w[:,2]<start],w[w[:,2]<start]);ev.update(r3_offset_m=q['offset_m'],r3_normal=q['road']['normal'],r3_kind='inferred road-facing shaft; rotationally symmetric proxy');evidence[key]=dict(kind='lamp',max_offset=float(np.linalg.norm(u[:,:2]-w[:,:2],axis=1).max()))
   else:
    H=Terrain(source,h['terrain']);before=[];after=[];assert len(f)==36 and len(w)==24
    for i in (1,2):
     a=f[i*12:i*12+12];ids=np.unique(a);assert np.array_equal(ids,np.arange(i*8,i*8+8));lower=ids[::2];before.append(H.local(w[a]));u[lower,2]=H.points(u[lower,:2]);u[lower,2]+=.0001-H.local(u[a]);after.append(H.local(u[a]));assert 0<=after[-1]<.005
    signed=H.local(u[f]);assert signed>=0 and np.max(abs(u-w))<.095;evidence[key]=dict(kind='bench',before=before,after=after,minimum=signed);ev.update(contact_r3=evidence[key])
   check=cgal(u,f);assert check==dict(valid=True,closed=True,intersect=False),check;ev['rt_check']=check;filename=key+'_proxy.npz';np.savez_compressed(paths/filename,v=u,f=f);item.update(rt_mesh=filename,rt_mesh_sha=sha(paths/filename))
  extras.append(item)
 for x in ar['extras']:
  key=x['id'];v,f=np.array(x.pop('v'),'f4'),np.array(x.pop('f'),'i4');filename=key+'.npz';np.savez_compressed(paths/filename,v=v,f=f);x.update(mesh=filename,topology='open_surface',source='inferred');extras.append(x)
 assert len(lights)==vfy['n']['changed'] and len(ar['extras'])==vfy['n']['new_glass'];patch=paths/'plan.json';save(patch,dict(site=s,extras=extras,assignments=assignment));save(d/'proxy.json',evidence);build(source,dest,[patch]);manifest=load(dest/'manifest.json');manifest.update(bundle=dict(display=vfy['model'],delta=vfy['changes'],proxy=sha(d/'proxy.json'),patch=sha(patch),r3='material and attached surfaces; proxy crowns and stems; no water decals',candidate=True),acceptance=dict(verdict='HOLD',scope='integrated trial; not independent acceptance'));save(dest/'manifest.json',manifest);opt=load(d/'load_options.json');opt['manifest_sha256']=sha(dest/'manifest.json');save(d/'load_options.json',opt)
if __name__=='__main__':
 for s in sys.argv[2:]:process(s,sys.argv[1])
