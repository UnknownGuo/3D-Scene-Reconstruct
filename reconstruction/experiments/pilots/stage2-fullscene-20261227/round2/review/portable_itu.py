"""3.5 GHz only. Import this local module and call load(), not the XML alone.
CPU Sionna RT 2.2.0, one solver at a time; not for concurrent calls, frequency sweeps or gradients.
"""
from pathlib import Path
import importlib.metadata,hashlib,json
import numpy as np
from sionna.rt import RadioMaterial,load_scene
import drjit as dr
import mitsuba as mi
HERE=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,why):
 if not ok:raise ValueError(why)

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


def verified(root):
 cfg=json.loads((root/'binding.json').read_text());require(cfg['loader']==sha(Path(__file__)) and cfg['hz']==3500000000,'loader or frequency mismatch');require(cfg['parent']==sha(root/'rt/manifest.json'),'welded parent mismatch');
 for rel,h in cfg['files'].items():
  p=(root/rel).resolve();require(root in p.parents and sha(p)==h,'modified file: '+rel)
 return cfg

def load(root=HERE,frequency_hz=3500000000):
 require(frequency_hz==3500000000,'3.5 GHz only');require(importlib.metadata.version('sionna-rt')=='2.2.0' and mi.variant()=='llvm_ad_mono_polarized','requires Sionna RT 2.2.0 on CPU');root=Path(root).resolve();cfg=verified(root);scene=load_scene(str(root/'rt/scene.xml'),merge_shapes=False);scene.frequency=float(cfg['hz']);meta=json.loads((root/'rt/manifest.json').read_text());faces={x['id']:x['faces'] for x in meta['objects']};require(set(scene.objects)==set(faces),'shape IDs');
 for key,rec in cfg['tables'].items():
  table=np.load(root/'tables'/(key+'.npy'),allow_pickle=False);require(table.shape==(faces[key],5)and table.dtype==np.dtype('<f4')and np.isfinite(table).all()and hashlib.sha256(table.tobytes()).hexdigest()==rec['table'],'invalid coefficients '+key);scene.objects[key].radio_material=FaceMaterial('joined_'+key,table)
 return scene
if __name__=='__main__':print(len(load().objects),'objects; 3.5 GHz; enable diffraction and edge_diffraction when solving')
