from core import *
from itu_load import open_joined
from perface import dr, test,jsonready
import sys, time
from collections import Counter
from edges2 import write

def run(s,i,n):
 d=Path('assembled_g2')/s;p=d/'eaves/plan.json';plan=load(p);out=Path('review/continuity')/s;out.mkdir(parents=True,exist_ok=True);targets=[x for x in plan['edges'] if 'probe'in x][i::n];assert sha('review/edges2.py')==plan['code'];dr.set_thread_count(2);a,m,hashes=open_joined(d);dr.set_thread_count(2)
 info=dict(site=s,materials=m,hashes=hashes,source=sha(__file__),loader=sha('review/itu_load.py'),itu=sha('review/perface.py'),plan=sha(p),runtime=sha('src/rf.py'),links=sha(P/'src/rtlinks.py'),scope='Welded shape with primitive-indexed ITU values. Same shots and masks. Not XML-only.')
 dest=out/'bound.json';tmp=out/('binding_%02d.json'%i);write(tmp,info)
 try:os.link(tmp,dest)
 except FileExistsError:pass
 assert sha(dest)==sha(tmp);tmp.unlink();h=sha(dest);c=Counter();t=time.monotonic();print('bound',s,len(m),'targets',len(targets),flush=True)
 for j,x in enumerate(targets):
  q={k:np.array(v)if isinstance(v,list)else v for k,v in x['probe'].items()};fname=out/(x['name']+'.json');req(not fname.exists(),'duplicate writer');tr={}
  for label,b in [('joined_off',False),('joined_on',True)]:
   v=test(*a,x['object'],q,plan['samples'],plan['seed'],edge=b);tr[label]=v;c[label]+=v['pass_physics']
  write(fname,dict(binding=h,plan=info['plan'],probe=x['probe'],trials=tr))
  if j%35==0 or j==len(targets)-1:print(s,j+1,len(targets),c,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
 for s in sys.argv[3:]:run(s,int(sys.argv[1]),int(sys.argv[2]))
