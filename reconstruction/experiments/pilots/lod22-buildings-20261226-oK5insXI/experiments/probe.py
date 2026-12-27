from foundation import *
from meshcraft import *
from audit import *
for case in ['tower','home','village']:
 os.chdir(ROOT/'runs'/case)
 c,j,A=runtime(); k=c['target'];db=bundles(src(c['coarse']));P=sh.from_geojson(c['roof']);Q=sh.from_geojson(c['wall'])
 print(case,k,len(P.exterior.coords),len(Q.exterior.coords),'areas', P.area,Q.area)
 print("roof",P if P.area<100 else 'big')
 for ext in ['.core','.wall','.roof']:
  v,f=part(db,k+ext); e=edges(f)
  print(ext,len(v),len(f),'boundary',len(e),'range',v[:,2].min(),v[:,2].max(), 'up', upward(v[f]).sum())
  if len(e) and ext!='.roof':
   ids=wall_loop(v,f);print(' z upper', np.round(np.quantile(v[ids,2],[0,.5,1]),3),'remaining',v[np.setdiff1d(np.arange(len(v)),ids),2].max(), 'area',sh.Polygon(v[ids,:2]).area)
 u=A['U']; z=roofs_at(tris(db,k+'.roof'),u)
 print('old error',stats(z-u[:,2]) if np.isfinite(z).all() else np.isnan(z).sum())
 print('body',load('buildings.json')[k].get('profile'),{a:b for a,b in load("lowrise_screen.json")[k].items() if len(str(b))<48})
 print('frame count',len(load('frames.json')['frames']))
 try:print('wall',wall_parts(c,c['z0']-1.3)[1].area)
 except Exception as e: print('error',e)
