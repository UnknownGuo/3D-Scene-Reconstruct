from core import *
from pathlib import Path
from rtmodel import readmesh,FACETS,digest
from functools import lru_cache
import numpy as np,ctypes,trimesh,sys,math
from scipy.spatial import cKDTree
from collections import Counter,defaultdict
X=Path(__file__).resolve().parents[1];D=X/'review11';H=X/'checks/intersect8.so';f=ctypes.CDLL(str(H)).clash;f.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_int];f.restype=ctypes.c_int

def collide(a,b,segment=False):
 a=np.ascontiguousarray(a,'d');b=np.ascontiguousarray(b,'d')
 if len(a)==0 or len(b)==0:raise ValueError('empty mesh')
 assert (a.shape==(2,3) if segment else a.shape[1:]==(3,3))and b.shape[1:]==(3,3)
 h=f(a.ctypes.data,0 if segment else len(a),b.ctypes.data,len(b));assert h in [0,1];return bool(h)

Y=X/sys.argv[1];out=X/'stemstudy12'/Y.name;out.mkdir(exist_ok=True,parents=True)
for site in sites:
 geo=X/'native11'/site/'geometry.json';keys={k for k,v in load(geo)['selected'].items() if v=='canopy'}
 for scope in ['rt','welded/rt']:
  r=Y/site/scope;file=r/'manifest.json';m=load(file);obj={u['id']:u for u in m['objects']};tag=site+('-w' if '/'in scope else '-s');rows={}
  def read(k):
   o=obj[k];v,i=readmesh(r/o['mesh']);assert digest(v)==o['xyz_sha256']and digest(i)==o['tri_sha256'];return v[i]
  for k,j in m['entities'].items():
   if j['kind']!='trunk' or j['meta']['parent'] not in keys:continue
   p=j['meta']['parent'];a=read(p);b=read(k);t=collide(a,b);x=b.reshape(-1,3);ctr=(x.min(0)+x.max(0))*.5;lo=float(ctr[2]-(x[:,2].max()-x[:,2].min())*.5);hi=float(x[:,2].max());l=lo;h=hi+30.;axis=collide(np.array([[*ctr[:2],l],[*ctr[:2],h]]),a,True)
   for _ in range(24 if axis else 0):
    mid=.5*(l+h)
    if collide(np.array([[*ctr[:2],lo],[*ctr[:2],mid]]),a,True):h=mid
    else:l=mid
   rows[k]=dict(parent=p,contact=t,axis=axis,top_gap=h-hi if axis else None,base_z=lo,top_z=hi,axis_first=h if axis else None,source=sha(r/obj[k]['mesh']),crown=sha(r/obj[p]['mesh']))
  assert (not (out/(tag+'.json')).exists())or not load(out/(tag+'.json'))['rows'];print(site,scope,len(rows),sum(v['contact']for v in rows.values()),sum(not v['axis']for v in rows.values()),max((v['top_gap']for v in rows.values()if v['axis']),default=0));save(out/(tag+'.json'),dict(script=sha(__file__),input=sha(geo),manifest=sha(file),rows=rows))
