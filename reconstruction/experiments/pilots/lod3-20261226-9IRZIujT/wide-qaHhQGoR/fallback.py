"""Continue the same registered survey, fitting and readback with local proposal mode. No modifications to original trials."""
from pathlib import Path
import json,os,sys,time,subprocess,concurrent.futures,datetime,fcntl,traceback
W=Path(__file__).resolve().parent;A=W.parent;B=A/'jobs'/W.name;O=B/'offline'
def read(p):return json.loads(p.read_text())
def now():return datetime.datetime.now().isoformat(timespec='seconds')
def record(k,stage):
    print(now(),k,stage,flush=True)
    p=W/'alt_states'/(k.replace('/','-')+'.json');tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(key=k,stage=stage,updated=now())));tmp.replace(p)
def task(k):
    src=B/k;q=O/k
    with (W/'log'/(k.replace('/','-')+'.offline')).open('a')as f:
        try:
            q.mkdir(parents=True,exist_ok=True)
            if (q/'delivery.json').exists():record(k,'exported');return
            record(k,'detect')
            if not(q/'fit3.json').exists():
                for name in ['source.json','surface.npz','side_sources.json','facades.json','roof.png','walls.png','bands.json','roof.json','walls.json','relief.png']+['side%d.%s'%(i,ext)for i in range(4) for ext in ['npz','png']]:
                    if (src/name).exists() and not (q/name).exists():os.link(src/name,q/name)
                subprocess.run([sys.executable,'-u',W/'local.py',q],cwd=A,stdout=f,stderr=subprocess.STDOUT,check=True)
            record(k,'assemble')
            if not any(r['role']=='review' for r in read(q/'source.json')['framebook']) and not(q/'metrics.json').exists():
                subprocess.run([sys.executable,'-u',W/'no_review.py',q],cwd=A,stdout=f,stderr=subprocess.STDOUT,check=True)
            subprocess.run(['bash',W/'finish.sh',q],cwd=A,stdout=f,stderr=subprocess.STDOUT,check=True)
            assert(q/'delivery.json').exists()
            record(k,'exported')
        except Exception:
            traceback.print_exc(file=f);record(k,'failed')
def main():
    lock=(W/'fallback.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name in ('manifest','frozen','fallback'):subprocess.run(['sha256sum','--quiet','-c',str(W/(name+'.sha256'))],cwd=A,check=True)
    ks=[r['key']for r in read(W/'manifest.json')['rows']]
    (W/'alt_states').mkdir(exist_ok=True);O.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=7)as pool:
        jobs=[];seen=set()
        while True:
            jobs=[j for j in jobs if not j.done()]
            target=int((W/'alt_workers').read_text())
            if (W/'stopalt').exists():break
            if len(jobs)>=target or int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])<7*1048576:time.sleep(3);continue
            keys=[]
            for k in ks:
                if k in seen:continue
                p=B/k
                if (p/'delivery.json').exists() or (O/k/'delivery.json').exists():seen.add(k);continue
                if (p/'side_sources.json').exists() and not(p/'fit3.json').exists():keys.append(k)
            if not keys:
                if len(seen)==len(ks):break
                time.sleep(6);continue
            k=next((k for k in keys if (B/k/'prepared.txt').exists()),keys[0]);seen.add(k);jobs.append(pool.submit(task,k));time.sleep(1.5)
    print(now(),'closed',flush=True)
if __name__=='__main__':main()
