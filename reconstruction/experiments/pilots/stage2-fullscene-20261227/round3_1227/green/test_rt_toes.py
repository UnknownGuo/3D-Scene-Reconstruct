import numpy as np,sys,json
from pathlib import Path
G=Path(__file__).resolve().parent;R=G.parents[1]/'round2';sys.path[:0]=[str(R/'src'),str(R.parent/'assets')]
from contact import Terrain,readmesh
from curate import cgal
p=R/'assembled_d5/plymouth/rt';m=json.loads((p/'manifest.json').read_text());H=Terrain(p,m['terrain']);n=0
for x in m['objects']:
 if x['kind']!='bench':continue
 v,f=readmesh(p/x['mesh']);trial=G/'rt_candidates'/(x['id']+'.npz');a=np.load(trial) if trial.exists() else dict(v=v,f=f);u=a['v'];assert np.array_equal(f,a['f']) and np.array_equal(v[:,:2],u[:,:2]) and np.array_equal(v[:8],u[:8]) and np.array_equal(v[9::2],u[9::2]);n+=1
 assert cgal(u,f)==dict(valid=True,closed=True,intersect=False)
 gaps=[H.local(u[f[k:k+12]]) for k in [12,24]];print(x['id'],gaps);assert all(0<=g<.005 for g in gaps),'RT proxy feet cross the terrain'
assert n==2;print('PASS two unchanged-top RT candidates; separate, not deployed')
