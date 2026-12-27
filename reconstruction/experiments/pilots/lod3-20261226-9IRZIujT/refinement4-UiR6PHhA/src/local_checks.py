from probes4 import *
from critic4 import process as classify
import concurrent.futures
def verdict(k):
    return classify(k,'verdict')
def main():
    priority=sys.argv[1:];ks=list(dict.fromkeys(priority+list(readlist())))
    failures=[]
    done=set()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        tasks={}
        while len(done)<len(ks):
            count=0
            for key in ks:
                if key in done:continue
                q=DATA/key
                if not (q/'rays.json').exists()or not(q/'wide.json').exists():continue
                probe(q)
                if load(q/'probes.json')['rows']:tasks[pool.submit(verdict,key)]=key
                done.add(key);count+=1
            if not count:
                if not all((D/'logs'/(n+'.exit')).exists() for n in ('stereoAll','recess')):time.sleep(5)
                else:
                    missing=[k for k in ks if k not in done]
                    if missing:raise ValueError(missing)
        for j,k in tasks.items():
            if not j.result():failures.append(k)
    print(now(),'complete',len(done),len(tasks),'missing',failures)
    need(not failures,'failed')
if __name__=='__main__':main()
