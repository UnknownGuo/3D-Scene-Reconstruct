"""Refresh results and export unscored candidates when a review camera does not exist. Never treats failed measurements as scores."""
import json,os,subprocess,time,sys,datetime,fcntl
from pathlib import Path
W=Path(__file__).resolve().parent;A=W.parent;B=A/'jobs'/W.name
def now():return datetime.datetime.now().isoformat(timespec='seconds')
def read(p):return json.loads(p.read_text())
def refresh(n):
    with (W/'refresh.log').open('a')as f:
        print(now(),'collect',n,file=f,flush=True)
        subprocess.run([sys.executable,'-u',W/'collect.py'],stdout=f,stderr=subprocess.STDOUT,check=True)
def handle(s):
    k=s['key'];name=k.replace('/','-');p=B/k
    if(p/'delivery.json').exists():return
    if s['stage']=='finish_failed' and not (W/'log'/(name+'.supplement')).exists():
        if not(p/'source.json').is_file() or any(r['role']=='review'for r in read(p/'source.json')['framebook']):return
        if not (p/'fit3.json').is_file():return
        with (W/'log'/(name+'.supplement')).open('x')as f:
            print(now(),'unscored export',k,flush=True)
            if subprocess.run([sys.executable,'-u',W/'no_review.py',p],stdout=f,stderr=subprocess.STDOUT).returncode:return
            subprocess.run(['bash',W/'finish.sh',p],stdout=f,stderr=subprocess.STDOUT)
if __name__=='__main__':
    lock=(W/'monitor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    last=sum(x['done']for x in read(W/'summary.json'))
    while not (W/'stopmonitor').exists():
        states=[read(x)for x in (W/'states').glob('*.json')]
        for s in states:
            if s['stage'].endswith('failed'):handle(s)
        done=sum((B/s['key']/'delivery.json').is_file()for s in states)
        print(now(),len(states),done,flush=True)
        stop=len(states)==171 and all(s['stage']=='delivered' or s['stage'].endswith('_failed') for s in states)
        if done>=last+24 or stop:
            refresh(done);last=done
        if stop:break
        time.sleep(42)
