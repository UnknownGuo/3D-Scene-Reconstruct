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

site='a_full';r=X/'native11'/site/'rt';m=load(r/'manifest.json');mesh={v['id']:v for v in m['objects']};root=X/'stemstudy12';z=np.load(root/'display'/('a_full.npz'));idx=load(root/'native11/a_full-s.json')['rows'];ret={};stat=Counter()
for i,o in idx.items():
 p=o['parent'];a,f0=readmesh(r/mesh[p]['mesh']);v,f1=readmesh(r/mesh[i]['mesh']);b=z['v'+i];g=z['f'+i];yes=collide(a[f0],b[g]);hit=collide(a[f0],v[f1]);assert hit==o['contact'];d=float(b[:,2].min()-v[:,2].min());top=float(b[:,2].max()-v[:,2].max());stat[yes,hit]+=1;ret[i]=dict(parent=p,display=yes,rt=hit,delta_low=d,delta_high=top,vertices=len(b),faces=len(g));
 if not yes:print('MISSING',i,hit,top,o['top_gap'])
print(stat,'base',max(abs(v['delta_low'])for v in ret.values()),'tops',min(v['delta_high']for v in ret.values()),max(v['delta_high']for v in ret.values()),'faces',Counter(v['faces']for v in ret.values()));save(root/'direct.json',dict(evidence=sha(root/'display'/('a_full.npz')),script=sha(__file__),rows=ret))
