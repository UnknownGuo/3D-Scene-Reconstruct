from pathlib import Path
import ctypes as ct, numpy as np, sys,json
from core import P,save,req,sha

def compute(v,f,origin,shape,step):
 v=np.ascontiguousarray(v,dtype='f8');f=np.ascontiguousarray(f,dtype='i4');origin=np.ascontiguousarray(origin,dtype='f8')
 req(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all() and f.ndim==2 and f.shape[1]==3 and f.min()>=0 and f.max()<len(v) and step>0 and origin.shape==(2,),'invalid mesh')
 lo=np.full(shape,np.inf);hi=-lo.copy();fn=ct.CDLL(str(Path(__file__).with_name('libupper.so'))).ranges;fn.restype=None;fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int,ct.c_double,ct.c_void_p,ct.c_void_p]
 fn(v.ctypes.data,f.ctypes.data,len(f),origin.ctypes.data,*shape,step,lo.ctypes.data,hi.ctypes.data);hi[hi==-np.inf]=np.nan;lo[lo==np.inf]=np.nan;return lo,hi

def levels(site,terrain,out):
 src=P/'revision2/terrain/sample'/(site+'.npz');sample=np.load(src);m=sample['m'];step=float(sample['step']); origin=sample['bounds'][:2];data=np.load(terrain);lo,hi=compute(data['v'].astype('f4'),data['f'],origin,m.shape,step); empty=~np.isfinite(hi);wet=(m==list(sample['materials']).index('water'));w=sample['corners'].mean(-1);qa=json.loads((P/'revision2/terrain/qa'/(site+'.json')).read_text()); cc=[]
 for c in qa.get('components',[]):
  if c.get('keep',True):continue
  ij=tuple(np.asarray(c['cells']).T);dz=hi[ij]-c['wl'];cc.append(dict(n=len(dz),xy=origin+(np.array(c['cells'][0][::-1])+.5)*step,max_above_m=float(dz.max()),high_cells=int((dz>2).sum())))
 from scipy.ndimage import binary_erosion
 inner=binary_erosion(wet,np.ones((3,3)),iterations=2);nz=inner&(hi-w>2)
 save(out/'height.json',dict(site=site,sha=sha(terrain),missing_upper=int(empty.sum()),prior_components=cc,wet_cells=int(wet.sum()),water_interior=int(inner.sum()),high_interior=int(nz.sum()),locations=np.argwhere(nz),max_height_m=float(np.nanmax(hi))))
 req(not empty.any(),'unbounded terrain envelope');np.savez_compressed(out/'upper.npz',heights=hi,origin=origin,step=step,terrain_sha=sha(terrain))
if __name__=='__main__':levels(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
