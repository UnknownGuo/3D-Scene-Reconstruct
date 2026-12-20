"""Run image grid utilities on a development derivative only, before opening external checks."""
from grid_check import *
site='mixed_demo';folder=path_for(site,'w01')
record=verify(folder);trial=load(folder/'evaluation/overlays.json')
LIMITS[site]=4
it=isolated(site,dict(batch='w01',source=record['source'],frozen=fingerprint(record['release'])))
p,poses,batch=next(it)
a,b=geometry(path_for(site,'r01')),geometry(folder)
rows=[]
for name,real,valid,world,pts,v in it:
    before,after=[project_scene(m,world,real,valid,pts)for m in [a,b]]
    k=next(t for t in trial['rows']if t['name']==name)
    require(abs(after['frame']-k['coverage'])<1.e-6 and after['footprint']==k['building'],'projection parity')
    writepic(X/'checks'/('demo-'+name+'.jpg'),dots(real,pts,v))
    writepic(X/'checks'/('marked-'+name+'.jpg'),marked(real,pts,'X'*24,before['values'],after['values']))
    rows.append(dict(labels='X'*24,before=before,after=after))
    log(name,'parity',k['building'],k['pixels'])
print(summarize(rows)['edges'])
