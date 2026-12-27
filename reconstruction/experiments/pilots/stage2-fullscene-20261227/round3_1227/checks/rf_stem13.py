from core import *
from rf import scenario,dr,bound
import importlib.metadata,sys,time
from pathlib import Path
X=Path(__file__).resolve().parents[1];d=X/'rf_stem13'
def solve(s,i,n):
 dr.set_thread_count(1);r=X/'stem13'/s;rt=r/'rt';m=load(rt/'manifest.json');c=Path('control7',s,'cold.json');base=load(c);plan=Path('assembled_d5',s,'eaves/plan.json');doc=load(plan);out=d/s;out.mkdir(exist_ok=True,parents=True);rows=[q for q in doc['edges'] if 'probe'in q][i::n];inputs=dict(plan=sha(plan),old=sha(c),new=sha(rt/'manifest.json'),checks=sha(r/'rt_check.json'));assert sha(plan)==base['plan'] and base['script']==sha(P/'src/rtlinks.py')and base['adapter']==sha('src/rf.py')and load(r/'rt_check.json')['all_indices_bitwise'] and base['seeds']==[42,73] and base['n']==doc['samples']==262144;assert base['map']==sha(Path('assembled_d5',s,'rt/topology/split_membership.npz')) and sha(rt/'topology/split_membership.npz')==m['split_membership_sha256'] and load(r/'physical.json')['scope']['rt']['manifest']==load(r/'rt_check.json')['file_sha256']['manifest.json']==sha(rt/'manifest.json') and load(r/'verdict.json')['blend']==m['bundle']['display']==sha(r/'model.blend') and m['bundle']['stem_map']==sha(r/'verdict.json');t0=time.monotonic()
 if not rows:return
 native=scenario(rt);dr.set_thread_count(1);conditions=[dr.thread_count(),float(native[0].frequency[0]),doc['samples'],importlib.metadata.version('sionna-rt')];assert conditions==[1,3500000000,262144,'2.2.0'];print('start',s,i,n,len(rows),flush=True)
 for j,u in enumerate(rows):
  p=out/(u['name']+'.json');ref=c.parent/p.name;old=load(ref);assert old['probe']==u['probe']and old['binding']==sha(c)and u['object'] in m['split_entities'];q={k:np.asarray(v)if isinstance(v,list)else v for k,v in u['probe'].items()};assert q['test']=='diffraction';rec=dict(inputs=inputs,probe=u['probe'],runner=sha(__file__),old=sha(ref),conditions=conditions);trials={}
  if p.exists():
   prev=load(p);assert all(prev[k]==v for k,v in rec.items()) and set(prev['trials'])=={'42','73'};continue
  for seed in base['seeds']:
   assert dr.thread_count()==1;y=bound(native,rt,m,u['object'],q,doc['samples'],seed,True);y.pop('seconds',None)
   if 'samples' in y:assert y['samples']==doc['samples'] and y['seed']==seed and y['free_edges']
   else:assert y==dict(pass_physics=False,paths=0,reason='no_path')
   trials[str(seed)]=y
  tmp=p.with_suffix('.part');save(tmp,dict(**rec,trials=trials));tmp.rename(p)
  if (j+1)%30==0 or j==len(rows)-1:print(s,i,j+1,len(rows),round(time.monotonic()-t0,2),flush=True)
for s in sys.argv[3:]:solve(s,int(sys.argv[1]),int(sys.argv[2]))