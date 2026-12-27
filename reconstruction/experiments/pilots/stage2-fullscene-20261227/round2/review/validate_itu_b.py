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

def run(s,slot,total):
 d=Path('bridge_5b',s).resolve();cfg=load(d/'binding.json');binding=sha(d/'binding.json');p=Path('assembled_d5')/s/'eaves/plan.json';req(cfg['seed_plan']==sha(p),'plan drift');plan=load(p);module=importlib.util.spec_from_file_location('isolated_itu',d/'load_itu.py');reader=importlib.util.module_from_spec(module);module.loader.exec_module(reader);dr.set_thread_count(2);negative=False
 try:reader.load(frequency_hz=900000000)
 except ValueError as e:negative=str(e)=='3.5 GHz only'
 req(negative,'unsafe frequency accepted');sc=reader.load();dr.set_thread_count(2);sc.tx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V');sc.rx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V');tx=Transmitter('test_tx',[0.,0.,1.]);rx=Receiver('test_rx',[0.,1.,1.]);sc.add(tx);sc.add(rx);a=(sc,PathSolver(),tx,rx);binding_info=dict(cold_ids=len(sc.objects),binding=binding,negative=negative,code=sha(__file__),version=importlib.metadata.version('sionna-rt'));src=d/('cold-%d.json'%slot);write(src,binding_info)
 try:os.link(src,d/'cold.json')
 except FileExistsError:pass
 req(sha(src)==sha(d/'cold.json'),'inconsistent loads');src.unlink();cases=[x for x in plan['edges']if 'probe'in x][slot::total];print('cold',s,len(sc.objects),len(cases),flush=True)
 if not cases:return
 old=scenario(d/'rt');dr.set_thread_count(2);start=time.monotonic();lost=0
 for i,row in enumerate(cases):
  out=d/'reports'/(row['name']+'.json');req(not out.exists(),'duplicate');q={k:np.array(v)if isinstance(v,list)else v for k,v in row['probe'].items()};t=row['object'];n=plan['samples'];seeds=cfg['seeds'];one=test(*a,t,q,n,seeds[0],edge=True);two=test(*a,t,q,n,seeds[1],edge=True);par=test(*old,t,q,n,seeds[1]);lost+=int(par['pass_physics']and not two['pass_physics']);write(out,dict(code=sha(__file__),binding=binding,query=row['probe'],samples=n,seeds=seeds,repeat=one,other=two,other_parent=par));
  if not i%40 or i+1==len(cases):print(s,i+1,len(cases),lost,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
 for s in sys.argv[3:]:run(s,int(sys.argv[1]),int(sys.argv[2]))
