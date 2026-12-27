"""Secondary experiment only: material lookup on the original joined parent.
No edits to Sionna, scene.xml, or any split probe. Single solver at a time,
3.5 GHz, Sionna RT 2.2.0 llvm_ad_mono_polarized; not a default XML loader.
"""
from core import *
from rf import scenario,dr,test,jsonready
from sionna.rt import RadioMaterial
from rtmodel import frequency_params
from collections import Counter
import mitsuba as mi,sys,importlib.metadata
class FaceMaterial(RadioMaterial):
 def __init__(self,name,matrix):
  super().__init__(name=name);self.arrays={key:mi.Float(np.ascontiguousarray(col,dtype='f4'))for key,col in zip(['_eta_r','_sigma','_d','_s','_kx'],matrix.T)}
 def _invoke(self,func,ctx,si,*args,**kwargs):
  old={key:getattr(self,key)for key in self.arrays}
  try:
   for key,arr in self.arrays.items():
    setattr(self,key,dr.gather(mi.Float,arr,si.prim_index,si.prim_index<dr.width(arr)))
   return func(ctx,si,*args,**kwargs)
  finally:
   for key,val in old.items():setattr(self,key,val)
 def sample(self,ctx,si,*args,**kwargs):return self._invoke(super().sample,ctx,si,*args,**kwargs)
 def eval(self,ctx,si,*args,**kwargs):return self._invoke(super().eval,ctx,si,*args,**kwargs)
 def pdf(self,ctx,si,*args,**kwargs):return self._invoke(super().pdf,ctx,si,*args,**kwargs)

def continuous(scene,root):
 req(importlib.metadata.version('sionna-rt')=='2.2.0'and mi.variant()=='llvm_ad_mono_polarized','unexpected ABI');rt=root/'rt';a=load(rt/'manifest.json');b=load(root/'welded/rt/manifest.json');w={x['id']:x for x in b['objects']};p={x['id']:x for x in a['objects']};lib=load(rt/'materials.json');mapping=rt/'topology/split_membership.npz';req(sha(mapping)==a['split_membership_sha256'],'bad membership');info={}
 with np.load(mapping) as mem:
  for key,q in a['split_entities'].items():
   ent=w[key];req(a['entities'][key]['source_welded_triangles']==ent['tri_sha256'],'parent changed');rows=np.full((ent['faces'],5),np.nan);counts=Counter()
   for part in q['shape_ids']:
    index=mem[part+'_face'];req(np.isnan(rows[index]).all() and len(np.unique(index))==len(index),'overlap');material=p[part]['material'];params=frequency_params(lib,material,3500000000);rows[index]=[params[k]for k in ('relative_permittivity','conductivity','thickness','scattering_coefficient','xpd_coefficient')];counts[material]+=len(index)
   req(np.isfinite(rows).all()and counts==q['materials'],'coverage');mat=FaceMaterial('joined_'+key,rows);scene.objects[key].radio_material=mat;info[key]=dict(counts=counts,table=hashlib.sha256(rows.astype('<f4').tobytes()).hexdigest())
 return info

def trial(d,dst,scope):
 w=d/'welded/rt';rt=d/'rt';check=d/'eaves/plan.json';plan=load(check);a=scenario(w);dr.set_thread_count(2);by=continuous(a[0],d);out=dict(rt=sha(rt/'manifest.json'),weld=sha(w/'manifest.json'),plan=sha(check),code=sha(__file__),materials=by,specular=[],edge=[],scope=scope);req(plan['radio']==out['rt'] and plan['welded']==out['weld'],'drift');print('BOUND',d.name,len(by),flush=True)
 def cast(k,q,seed,n):
  q={x:np.asarray(v) if isinstance(v,list)else v for x,v in q.items()};return test(*a,k,q,n,seed,edge=False)
 if (d/'rf.json').exists():
  for row in load(d/'rf.json')['specular']:
   for t in row['trials']:
    original=t['split'];k=row['object'];
    if not original['pass_physics']:continue
    v=cast(k,row['probe'],t['seed'],original['samples']);delta=v['best']['gain_db']-original['best']['gain_db']if v['pass_physics'] else None;out['specular'].append(dict(k=k,component=row['component'],current=v,delta_gain_db=delta));print('spec',k,delta,flush=True)
 for e in plan['edges']:
  if 'probe'not in e:continue
  p=d/'eaves'/(e['name']+'.json');prior=d.parents[1]/'assembled_g1'/d.name/'eaves'/p.name
  if scope=='first':
   if not prior.exists()or not load(prior)['drop']:continue
  elif not load(p)['drop']:continue
  q=e['probe'];v=cast(e['object'],q,plan['seed'],plan['samples']);out['edge'].append(dict(key=e['name'],current=v,source=sha(prior if scope=='first'else p)));print('edge',e['name'],v['pass_physics'],flush=True)
  if scope=='first':break
 with dst.open('x')as f:json.dump(out,f,allow_nan=False,indent=1,default=jsonready)
if __name__=='__main__':trial(Path(sys.argv[1]).resolve(),Path(sys.argv[2]),sys.argv[3])
