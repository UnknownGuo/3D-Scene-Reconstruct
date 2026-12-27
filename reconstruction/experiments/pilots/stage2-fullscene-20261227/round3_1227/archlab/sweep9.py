from core import *
from pathlib import Path
from rf import dr,test,scenario,bound
from rtlinks import jsonready
import sys,importlib.metadata
X=Path(__file__).resolve().parents[1];D=X/'archlab/evidence';slot,n=map(int,sys.argv[1:3]);dr.set_thread_count(1);assert importlib.metadata.version('sionna-rt')=='2.2.0'
for s in sorted({z['site']for z in load(D/'votes.json').values()if z['use']}):
 d=D/s;old={v['name']for v in load(X/'matched9'/s/'eaves/plan.json')['edges']if 'probe'in v};plan=d/'eaves/plan.json';q=load(plan);new=[t for t in q['edges']if 'probe'in t and t['name']not in old][slot::n]
 if not new:continue
 out=d/'sweep';out.mkdir(exist_ok=True,parents=True);rt=d/'rt';w=d/'welded/rt';assert q['radio']==sha(rt/'manifest.json') and q['welded']==sha(w/'manifest.json');m=load(rt/'manifest.json');a=scenario(w);b=scenario(rt);N=q['samples'];dr.set_thread_count(1);assert float(a[0].frequency[0])==float(b[0].frequency[0])==3.5e9
 for t in new:
  p=out/(t['name']+'.json');assert not p.exists();x={k:np.asarray(v)if isinstance(v,list)else v for k,v in t['probe'].items()};key=t['object'];trials={}
  for seed in (42,73):
   assert dr.thread_count()==1;trials[str(seed)]=dict(welded=test(*a,key,x,N,seed,edge=True),split=bound(b,rt,m,key,x,N,seed,True))
  tmp=p.with_suffix('.part');tmp.write_text(json.dumps(dict(samples=N,code=sha(__file__),plan=sha(plan),probe=t['probe'],trials=trials),default=jsonready,sort_keys=True,allow_nan=False));tmp.rename(p)
 print('DONE',s,slot,len(new),flush=True)