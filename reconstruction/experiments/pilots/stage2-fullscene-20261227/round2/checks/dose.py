import sys,json,numpy as np
from pathlib import Path
from rf import *
from sionna.rt import PathSolver
folder=Path(sys.argv[1]);src=R.parent/'integrated'/folder.name/'rt';abc=scenario(src);rt=folder/'rt';bc=scenario(rt);m=load(rt/'manifest.json');rows=load(folder/'rf.json')['additional'];report=[]
for det in (True,False):
 a=(abc[0],PathSolver(deterministic=det),*abc[2:]);b=(bc[0],PathSolver(deterministic=det),*bc[2:]);
 for x in rows:
  if x['object'] not in sys.argv[2:]: continue
  k=x['object'];p=x['probe'];p={j:np.array(v)if type(v)==list else v for j,v in p.items()}
  for n in [262144,1048576]:
   for reverse in (False,True):
    q=dict(p,tx=p['rx'],rx=p['tx']) if reverse else p
    w=test(*a,k,q,n,42);off=bound(b,rt,m,k,q,n,42,False);on=bound(b,rt,m,k,q,n,42,True)
    report.append(dict(deterministic=det,object=k,reverse=reverse,samples=n,welded=w,off=off,on=on));print(k,n,det,reverse,*[v['pass_physics'] for v in [w,off,on]],flush=True)
(folder/'dose.json').write_text(json.dumps(report,default=jsonready,indent=1))
