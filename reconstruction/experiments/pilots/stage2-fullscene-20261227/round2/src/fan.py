import sys, json
from pathlib import Path
from probes import scenario,dr
from rtlinks import test,visible,probes,jsonready,unit
from rf import bound,load,R,req,sha
import numpy as np
dr.set_thread_count(2)
def run(folder,old,output):
 m=load(folder/'manifest.json');src=old;site=m['site'];a=scenario(src);b=scenario(folder);md=load(src/'manifest.json');new={o['id']:o for o in m['objects']};rows=[]
 with np.load(folder/'topology/split_membership.npz') as ix:
  for tag,e in m['split_entities'].items():
   mat={int(i):new[n]['material'] for n in e['shape_ids'] for i in ix[n+'_face']}
   try: _,edges=probes(src,tag)
   except ValueError as err:
    if 'no truly sloped roof' not in str(err):raise
    edges=[]
   candidates=[q for q in edges if mat[q['primitive']]!=mat[q['wall_primitive']]]
   vis0,_=visible(a[0],candidates);vis,_=visible(a[0],candidates,fan=True)
   # Registered before observing split results: fixed longest view + first geometrically visible view at each of 5 fan directions.
   anchors={};
   for p in vis:anchors.setdefault(str(p.get('lifts')),p)
   locked=vis0[:1]+list(anchors.values());rows.append(dict(tag=tag,wedge_proposals=len(candidates),fan_visible=len(vis),targets=locked,results=[]))
 def put(path,payload):path.write_text(json.dumps(payload,default=jsonready,indent=1,allow_nan=False))
 lock=output.with_suffix('.schedule');put(lock,rows);ls=sha(lock)
 for row in rows:
  k=row['tag']
  for i,p in enumerate(row['targets']):
   outcomes=[]
   for seed in (42,73):
    w=test(*a,k,p,262144,seed);off=bound(b,folder,m,k,p,262144,seed,False);on=bound(b,folder,m,k,p,262144,seed,True)
    valid=w['pass_physics']and on['pass_physics'];outcomes.append(dict(welded=w,off=off,on=on,paired=valid,regression=w['pass_physics']and not on['pass_physics'],gain_delta_db=on['best']['gain_db']-w['best']['gain_db'] if valid else None))
   row['results'].append(outcomes);print(k,i,[(t['welded']['pass_physics'],t['off']['pass_physics'],t['on']['pass_physics']) for t in outcomes],flush=True)
 put(output,dict(site=site,registry_sha=ls,destination=sha(folder/'manifest.json'),source=sha(src/'manifest.json'),rows=rows))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
