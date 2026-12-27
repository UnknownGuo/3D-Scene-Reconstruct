from core import *
from rtmodel import FACETS, readmesh
from rf import scenario,test,bound,unit,dr,visible,jsonready
import sys,time,os
from collections import Counter

def write(p,v):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(v,ensure_ascii=False,default=jsonready,sort_keys=True,allow_nan=False));q.replace(p)
def build(d):
 rt=d/'rt';w=d/'welded/rt';m=load(rt/'manifest.json');old=load(w/'manifest.json');by={t['id']:t for t in old['objects']};ix=np.load(rt/'topology/split_membership.npz');out=Path(__file__).resolve().parents[1]/'eaves12'/d.name;out.mkdir(exist_ok=False,parents=True);assert not(out/'plan.json').exists();edges=[];pending=[];labs={r['id']:r['material'] for r in m['objects']}
 for key,part in sorted(m['split_entities'].items()):
  a=by[key];v,f=readmesh(w/a['mesh']);v=v.astype('f8');tri=v[f];n=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]));bank=np.memmap(w/'faces.bin',mode='r',dtype=FACETS,offset=a['face_start']*FACETS.itemsize,shape=(len(f),));mats=np.full(len(f),-1);roles=np.asarray(m['roles'])[bank['role']]
  for name in part['shape_ids']:mats[ix[name+'_face']]=m['material_names'].index(labs[name])
  req(mats.min()>=0,'membership gap');lookup={(i,j):k for k,r in enumerate(f.tolist())for i,j in zip(r,r[1:]+r[:1])};req(len(lookup)==3*len(f),'non-manifold parent')
  for (i,j),k in lookup.items():
   l=lookup[j,i]
   if mats[k]==mats[l] or roles[k] not in ('roof','arch','skylight') or roles[l] not in ('wall','parapet','step'):continue
   y=(v[i]+v[j])*.5;L=float(np.linalg.norm(v[i]-v[j]));row=dict(name=f'{key}_{k}_{l}',object=key,roles=[roles[k],roles[l]],materials=[m['material_names'][ii]for ii in mats[[k,l]]],length=L,edge=[i,j]);edges.append(row)
   if L<.35:row.update(reason='shorter than 0.35m per original generator');continue
   up=n[k];side=n[l]
   if up[2]<=.2 or abs(up@side)>.94 or side@(tri[k].mean(0)-y)>-1.e-5 or up@(tri[l].mean(0)-y)>-1.e-5:row.update(reason='not a convex illuminated eave by original generator');continue
   t=unit(up-(up@side)*side);u=unit(side-(side@up)*up);scale=float(np.clip(.7*L,1.75,5.))
   for lift in (.9,.38,1.5):pending.append(dict(test='diffraction',primitive=k,wall_primitive=l,group=int(bank['group'][k]),wall=int(bank['group'][l]),edge=[i,j],edge_xyz=v[[i,j]],edge_m=L,target=y,tx=y+scale*unit(lift*up-u),rx=y+scale*unit(lift*side-t),surface_normal=up,wall_normal=side,token=row['name']))
 if pending:
  sc=scenario(w);dr.set_thread_count(2);view,qa=visible(sc[0],pending);selected={}
  for q in view:selected.setdefault(q['token'],q)
  for row in edges:
   if 'reason'in row:continue
   if row['name']in selected:row['probe']=selected[row['name']]
   else:row['reason']='occluded at all predeclared stations'
 request=dict(ids=sorted(m['split_entities']),radio=sha(rt/'manifest.json'),welded=sha(w/'manifest.json'),scene=d.name,edges=edges,seed=42,samples=262144,scope='Supplement only; no 8-group cap. Each split roof/arch/skylight vs wall/parapet/step edge retained. First visible station by fixed ordering before any solver result. Short, concave and occluded retained with reason.',code=sha(__file__));write(out/'plan.json',request);print(d.name,len(edges),Counter(row.get('reason','observable')for row in edges),flush=True)


if __name__=='__main__':
 for s in sys.argv[1:]:build(Path(__file__).resolve().parents[1]/'native11'/s)