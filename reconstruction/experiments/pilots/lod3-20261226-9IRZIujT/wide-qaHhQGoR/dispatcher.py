from pathlib import Path
import os,sys,json,subprocess,time,datetime,fcntl,shutil
from collections import Counter
W=Path(__file__).resolve().parent;A=W.parent;B=A/'jobs'/W.name
def load(p):return json.loads(p.read_text())
def now():return datetime.datetime.now().isoformat(timespec='seconds')
def state(k):return W/'states'/(k.replace('/','-')+'.json')
def info(k):return load(state(k)) if state(k).exists() else dict(key=k,stage='pending',events=[])
def record(k,s,code=None):
    d=info(k);d.update(stage=s,updated=now());d['events'].append([now(),s,code])
    p=state(k);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d));tmp.replace(p)
    print(now(),k,s,code,flush=True)
def mem():return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/1048576
def worker(k,phase):
    q=B/k
    env=dict(os.environ,ONLY_FIT='1')
    if phase=='fit':
        cmd=['./agent',k,W.name]+(['--resume']if q.exists()else [])
    else:cmd=['bash',str(W/'finish.sh'),str(q)]
    log=W/'log'/(k.replace('/','-')+'.'+phase)
    with log.open('a') as f:
        print(now(),'start',phase,file=f,flush=True)
        return subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,cwd=A)
def run():
    fd=(W/'queue.lock').open('a');fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name in ('manifest','frozen'):subprocess.run(['sha256sum','--quiet','-c',str(W/(name+'.sha256'))],cwd=A,check=True)
    keys=[x['key'] for x in load(W/'manifest.json')['rows']]
    jobs={};last=0
    while True:
        cfg=load(W/'settings.json')
        for k,(p,t) in list(jobs.items()):
            rc=p.poll()
            if rc is None:continue
            del jobs[k];q=B/k
            if rc==0 and (q/('fit3.json' if t=='fit' else 'delivery.json')).exists():
                record(k,'fitted' if t=='fit'else 'delivered',rc)
            else:record(k,t+'_failed',rc)
        groups={k:info(k)['stage']for k in keys};st=Counter(groups.values())
        if len(jobs)==0 and all(s=='delivered' or s.endswith('_failed')for s in groups.values()):
            print(now(),'all traversed',st,flush=True);break
        if time.time()-last>45:
            print(now(),st,'available',round(mem(),1),flush=True);last=time.time()
        if (W/'pause').exists() or mem()<6 or shutil.disk_usage(A).free<30*1024**3:
            time.sleep(4);continue
        for phase,stage in [('finish','fitted'),('fit','pending')]:
            if sum(t==phase for p,t in jobs.values())>=cfg[phase]:continue
            k=next((k for k in keys if groups[k]==stage),None)
            if k is None:continue
            record(k,phase);jobs[k]=(worker(k,phase),phase)
        time.sleep(cfg.get('delay',2))
if __name__=='__main__':run()
