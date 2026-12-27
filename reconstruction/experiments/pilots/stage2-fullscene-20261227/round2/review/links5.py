"""Check original fixed tuples (also invalid ones) and mirror the identified split reflections on the continuous parent. No substitution in the production ledger."""
from core import *
from itu_load import open_joined
from perface import dr,test
from edges2 import write
import sys

def check(s):
 root=Path('assembled_d5',s); src=load(root/'rf.json');bind=Path('review/ct5',s,'bound.json');h=load(bind);dest=Path('review/links5',s+'.json');dest.parent.mkdir(exist_ok=True);req(not dest.exists(),'fresh run');a,m,f=open_joined(root);dr.set_thread_count(2);req(h['hashes']==f and h['materials']==m and h['loader']==sha('review/itu_load.py') and h['itu']==sha('review/perface.py') and sha(root/'rt/manifest.json')==src['candidate_sha'],'stale');out=dict(site=s,rf=sha(root/'rf.json'),binding=sha(bind),scene=src['candidate_sha'],source=sha(__file__),fixed=[],reindex=[],spec=[])
 def cast(k,query,ref):
  q={key:np.array(v) if isinstance(v,list) else v for key,v in query.items()};r=test(*a,k,q,ref['samples'],ref['seed'],edge=q['test']=='diffraction');ok=r['pass_physics'];b=dict(object=k,kind=q['test'],seed=ref['seed'],original=ref['pass_physics'],trial=r);b['pass']=ok
  if ok and ref['pass_physics']:
   b.update(diff_db=r['best']['gain_db']-ref['best']['gain_db'],diff_ns=r['best']['delay_ns']-ref['best']['delay_ns'])
  print(s,k,q['test'],ref['pass_physics'],ok,b.get('diff_db'),flush=True);return b
 for t in src['fixed']:
  out['fixed'].append(cast(t['object'],t['probe'],t['candidate']))
  if 'reindexed'in t:
   ref=t['reindexed'];c=ref['pretrace']['candidates'];req(len(c)==1,'nonunique');out['reindex'].append(cast(t['object'],dict(t['probe'],**c[0]),ref['candidate']))
 for t in src['specular']:
  for u in t['trials']:out['spec'].append(dict(cast(t['object'],t['probe'],u['split']),id=t['component']))
 write(dest,out)
if __name__=='__main__':
 for s in sys.argv[1:]:check(s)
