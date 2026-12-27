"""Third arm: hold BOTH diffraction flags, all rays and seeds fixed. Do not modify earlier runs."""
from core import *
from rf import dr, test, scenario, bound
from edges2 import write
import time,importlib.metadata,sys,os

def solve(s,i,n):
    dr.set_thread_count(1); t0=time.monotonic(); d=Path('assembled_d5',s); w=d/'welded/rt'; rt=d/'rt'; g=Path('bridge_5b',s); R=Path('control7',s);R.mkdir(exist_ok=True,parents=True)
    plan=d/'eaves/plan.json';doc=load(plan);m=load(rt/'manifest.json');b=load(g/'binding.json');a=Path('serial6/a',s);z=Path('serial6/b',s);cold=load(a/'cold.json');cert=load(Path('cert5',s+'.json'))
    req(sha(a/'cold.json')==sha(z/'cold.json') and b['parent']==doc['welded']==sha(w/'manifest.json') and b['split']==doc['radio']==sha(rt/'manifest.json') and sha(g/'rt/scene.xml')==sha(w/'scene.xml'),'geometry');req(sha(plan)==cold['plan']==b['seed_plan'] and sha(g/'binding.json')==cold['binding'] and cold['threads']==1 and cold['solver']==sha(P/'src/rtlinks.py') and cold['script']==sha('review/repeat6.py'),'solver drift')
    for k,h in cert['hashes'].items():req(h==sha(d/k),'stale '+k)
    req(importlib.metadata.version('sionna-rt')==cold['version']=='2.2.0' and b['seeds']==[42,73] and doc['samples']==262144,'settings');ref=scenario(w);native=scenario(rt);dr.set_thread_count(1);freq=[float(j[0].frequency[0]) for j in [ref,native]];req(freq==[3500000000,3500000000],'wrong f');out=R/('meta%d.json'%i)
    write(out,dict(site=s,producer=sha(__file__),script=sha(P/'src/rtlinks.py'),adapter=sha('src/rf.py'),bridge=sha(g/'binding.json'),plan=sha(plan),freq=freq,threads=dr.thread_count(),native=sha(rt/'scene.xml'),map=sha(rt/'topology/split_membership.npz'),reference=sha(w/'scene.xml'),seeds=b['seeds'],n=doc['samples'],version=cold['version']))
    try:os.link(out,R/'cold.json')
    except FileExistsError:pass
    code=sha(out);req(code==sha(R/'cold.json'),'different instances');out.unlink();rows=[t for t in doc['edges']if 'probe'in t][i::n];print('loaded',s,len(rows),freq,flush=True)
    for j,row in enumerate(rows):
        dst=R/(row['name']+'.json');req(not dst.exists(),'not fresh');pr=a/dst.name;orig=load(pr);req(sha(pr)==sha(z/dst.name)and orig['probe']==row['probe'] and orig['binding']==cold['binding'],'unpaired');new={};obj=row['object'];req(obj in m['split_entities'],'unbound split');q={k:np.array(v)if isinstance(v,list)else v for k,v in row['probe'].items()}
        for seed in b['seeds']:
            req(dr.thread_count()==1,'changed threads');N=doc['samples'];tt={'parent':test(*ref,obj,q,N,seed,edge=True),'split':bound(native,rt,m,obj,q,N,seed,True),'joined':orig['points']['on'+str(seed)]}
            for key,y in tt.items():
                y.pop('seconds',None)
                if 'samples' not in y:
                    req(y==dict(pass_physics=False,paths=0,reason='no_path') and key!='joined','no invocation');y.update(seed=seed,samples=N,free_edges=True)
                req(y['free_edges'] and y['seed']==seed and y['samples']==N,'noncomparable switch')
            new[str(seed)]=tt
        write(dst,dict(binding=code,probe=row['probe'],serial=sha(pr),trials=new))
        if j%20==0 or j==len(rows)-1:print(s,j+1,len(rows),round(time.monotonic()-t0,2),flush=True)
    write(R/('done%d.json'%i),dict(inventory={row['name']:sha(R/(row['name']+'.json'))for row in rows},binding=code,shards=n,slot=i))
if __name__=='__main__':
 for s in sys.argv[3:]:solve(s,int(sys.argv[1]),int(sys.argv[2]))
