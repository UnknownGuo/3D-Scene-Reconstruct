from core import *
from rf import dr,test as shoot,scenario,jsonready
from sionna.rt import Transmitter,Receiver,PlanarArray,PathSolver
import importlib.util,importlib.metadata,sys,time
from edges2 import write

def test(scene,solver,tx,rx,t,q,n,seed,edge=False):
 # Log the exact invocation *even when* rtlinks.test returns early for an empty PathSolver result.
 invoke=dict(samples=n,seed=seed,free_edges=edge)
 r=shoot(scene,solver,tx,rx,t,q,n,seed,edge=edge)
 if 'seed'not in r:req(r==dict(pass_physics=False,paths=0,reason='no_path'),'unexpected early return')
 else:req(all(r[k]==v for k,v in invoke.items()),'request mismatch')
 return {**invoke,**r}

def run(s,slot,total,rep):
 d=Path('bridge_5b',s).resolve();cfg=load(d/'binding.json');binding=sha(d/'binding.json');p=Path('assembled_d5')/s/'eaves/plan.json';req(cfg['seed_plan']==sha(p),'plan drift');plan=load(p);module=importlib.util.spec_from_file_location('isolated_itu',d/'load_itu.py');reader=importlib.util.module_from_spec(module);module.loader.exec_module(reader);dr.set_thread_count(1);negative=False
 try:reader.load(frequency_hz=900000000)
 except ValueError as e:negative=str(e)=='3.5 GHz only'
 req(negative,'unsafe frequency accepted');sc=reader.load();dr.set_thread_count(1);sc.tx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V');sc.rx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V');tx=Transmitter('test_tx',[0.,0.,1.]);rx=Receiver('test_rx',[0.,1.,1.]);sc.add(tx);sc.add(rx);a=(sc,PathSolver(),tx,rx);root=Path(os.getenv('CHECK6','serial6'),rep,s);root.mkdir(parents=True,exist_ok=True);record=dict(binding=binding,script=sha(__file__),plan=sha(p),threads=dr.thread_count(),site=s,seeds=cfg['seeds'],n=plan['samples']);req(record['threads']==1 and record['seeds']==[42,73]and record['n']==262144,'not serial');cs=root/('cold-%s.json'%slot);write(cs,dict(**record,loader=sha(d/'load_itu.py'),ids=len(sc.objects),negative=negative,version=importlib.metadata.version('sionna-rt'),solver=sha(P/'src/rtlinks.py'),adapter=sha('review/validate_itu_b.py')))
 try:os.link(cs,root/'cold.json')
 except FileExistsError:pass
 req(sha(cs)==sha(root/'cold.json'),'inconsistent loads');cs.unlink();cases=[x for x in plan['edges']if 'probe'in x][slot::total];print('cold',s,len(sc.objects),len(cases),flush=True)
 if not cases:return
 old=scenario(d/'rt');dr.set_thread_count(1);start=time.monotonic();lost=0
 for i,row in enumerate(cases):
  out=root/(row['name']+'.json');req(not out.exists(),'duplicate');q={k:np.array(v)if isinstance(v,list)else v for k,v in row['probe'].items()};t=row['object'];n=plan['samples'];points={};req(dr.thread_count()==1,'changed thread count')
  for seed in cfg['seeds']:
   for tx,tag,edge in ((old,'parent',False),(a,'on',True)):
    pt=test(*tx,t,q,n,seed,edge=edge);pt.pop('seconds',None);points[tag+str(seed)]=pt
   lost+=int(points['parent'+str(seed)]['pass_physics']and not points['on'+str(seed)]['pass_physics'])
  write(out,dict(**record,probe=row['probe'],points=points));
  if not i%20 or i+1==len(cases):print(s,i+1,len(cases),lost,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
 for s in sys.argv[4:]:run(s,int(sys.argv[2]),int(sys.argv[3]),sys.argv[1])
