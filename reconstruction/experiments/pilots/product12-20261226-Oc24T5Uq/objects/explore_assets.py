from pathlib import Path
import numpy as np,os,trimesh as tm
raw=Path(os.environ['PIPE'])/'assets/vehicles'
old=np.load(Path(os.environ['M44'])/'results/b_block/closed_car.npz')
for p in sorted(raw.glob('*.npz')):
 tag=p.stem
 print('===',tag)
 with np.load(p) as z:
  V,F,n=z['v'],z['f'],z['names']
  for part in sorted(set(n)):
   if part not in ('body',sorted(set(n))[1]):continue
   t=V[F[n[F[:,0]]==part]]
   v,idx=np.unique(np.round(t.reshape(-1,3),6),axis=0,return_inverse=True)
   f=idx.reshape(-1,3)
   m=tm.Trimesh(v,f,process=False)
   edges=np.sort(m.edges,axis=1)
   e,c=np.unique(edges,axis=0,return_counts=True)
   print('raw',part,len(v),len(f),'bad',sum(c==1),sum(c>2),'bodies',[(len(mm.faces),round(mm.volume,4),mm.is_volume)for mm in m.split(only_watertight=False,repair=False)][:18])
   if tag in ['box_truck','bus'] and any(c!=2):
    print('bad edges',v[e[c!=2]].round(4).tolist()[:38])
 if tag+'_v' in old:
  v,f,l=[old[tag+'_'+k] for k in ['v','f','part']]
  mesh=tm.Trimesh(v,f,process=False)
  print('M44',len(v),len(f),mesh.is_volume,mesh.is_watertight,mesh.euler_number,[(len(m.faces),m.is_volume,round(m.volume,6))for m in mesh.split(only_watertight=False,repair=False)][:15])
