from core import *
from pathlib import Path
import numpy as np,ctypes
from rtmodel import readmesh
X=Path(__file__).resolve().parents[1];s='a_full';D=X/'review11';ref=D/(s+'-physical.json');m=load(ref);pairs=sorted(set(tuple(sorted(t)) for t in m['scope']['rt']['clashes']));assert pairs==sorted(set(tuple(sorted(t)) for t in m['scope']['welded/rt']['clashes']));H=X/'checks/intersect8.so';f=ctypes.CDLL(str(H)).clash;f.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_int];f.restype=ctypes.c_int
raw=[Path('assembled_d5',s),X/'native11'/s];views={};stats={};row=[]
for j,l in enumerate(['raw_D5','raw_R3']):
 p=D/(l+'.npz');a=np.load(p);assert str(a['code'])==sha(X/'checks/compare_crowns11.py') and str(a['source'])==sha(raw[j]/'model.blend') and str(a['sheet'])==sha(ref);views[l]={k:a[k]for k in set(k for v in pairs for k in v)};stats[l]=sha(p)
for label,d in [('rt_D5',raw[0]),('rt_pre',X/'joined8'/s),('matched9',X/'matched9'/s),('native11',raw[1])]:
 p=d/'rt';md=load(p/'manifest.json');lib={e['id']:e for e in md['objects']};views[label]={};stats[label]=sha(p/'manifest.json')
 for k in views['raw_D5']:
  v0,f0=readmesh(p/lib[k]['mesh']);views[label][k]=v0[f0]
  if label=='native11' and k in load(d/'geometry.json')['selected']:assert np.array_equal(v0[f0],views['raw_R3'][k])
for i,j in pairs:
 vals=dict(keys=[i,j]);row.append(vals)
 for label,data in views.items():
  a,b=[np.ascontiguousarray(data[k],'d') for k in (i,j)];assert len(a)and len(b);val=f(a.ctypes.data,len(a),b.ctypes.data,len(b));assert val in (0,1);vals[label]=bool(val)
counts={k:sum(v[k]for v in row)for k in views};print('HISTORY',counts,'new over d5',sum(not v['rt_D5']for v in row),'new over pre',sum(not v['rt_pre']for v in row));save(D/'inherit.json',dict(pairs=row,counts=counts,code=sha(__file__),predicate=sha(H),audit=sha(ref),displays=sha(X/'checks/compare_crowns11.py'),old=sha(raw[0]/'model.blend'),new=sha(raw[1]/'model.blend'),scope='Only crown pairs flagged by both native variants; old negatives not enumerated.',**stats))
