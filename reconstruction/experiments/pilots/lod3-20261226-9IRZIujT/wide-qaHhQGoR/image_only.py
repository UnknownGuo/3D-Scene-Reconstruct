"""Drive original discovery on complete precomputed surveys. Disable unused CLI app catalog loading for these read-only image requests."""
from pathlib import Path
import json,os,sys,time,fcntl,datetime,subprocess,traceback
W=Path(__file__).resolve().parent;A=W.parent;B=A/'jobs'/W.name
load=lambda p:json.loads(p.read_text())
def now():return datetime.datetime.now().isoformat(timespec='seconds')
def put(p,rec):
    tmp=p.with_suffix('.write-'+str(os.getpid()));tmp.write_text(json.dumps(rec));tmp.replace(p)
def claim():
    with (W/'img.lock').open('a')as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        pending=[r['key']for r in load(W/'manifest.json')['rows']if not (W/'states'/(r['key'].replace('/','-')+'.json')).exists()]
        if len(pending)<4:return
        k=next((k for k in pending[::-1][:-2]if(B/k/'prepared.txt').exists()),None)
        if k is None:return
        p=W/'states'/(k.replace('/','-')+'.json')
        stamp=now();obj=dict(key=k,stage='image_only',updated=stamp,events=[[stamp,'image_only',None]],catalog=False)
        tmp=p.with_suffix('.claim-'+str(os.getpid()));tmp.write_text(json.dumps(obj))
        try:os.link(tmp,p)
        except FileExistsError:return
        return k,p
def work(k,p):
    q=B/k;log=W/'log'/(k.replace('/','-')+'.fit')
    with (q/'.lock').open('a')as fd,log.open('a')as f:
        fcntl.flock(fd,fcntl.LOCK_EX)
        env=dict(os.environ,PATH=str(W/'bin')+':'+os.environ['PATH'])
        print(now(),k,'start',flush=True);rc=-1
        try:
            assert (q/'prepared.txt').exists() and not(q/'delivery.json').exists()
            s=load(q/'source.json');assert s['site']+'/'+s['bid']==k and s['binding']['modeling_only'] and s['role']=='modeling'
            for phase,args in [('vision',['roof']),('vision',['walls']),('rescan',[]),('fit3',[])]:
                if args==['walls'] and not(q/'walls.png').exists():continue
                print(now(),phase,args,flush=True,file=f)
                rc=subprocess.run([sys.executable,'-u','src/'+phase+'.py',q,*args],cwd=A,stdout=f,stderr=subprocess.STDOUT,env=env).returncode
                if rc:break
        except Exception:
            traceback.print_exc(file=f);rc=99
        stage='fitted' if rc==0 and(q/'fit3.json').exists()else 'fit_failed'
        rec=load(p);stamp=now();rec.update(stage=stage,updated=stamp);rec['events'].append([stamp,stage,rc]);put(p,rec)
        print(now(),k,stage,rc,flush=True)
        return rc==0
for label in ('manifest','frozen'):subprocess.run(['sha256sum','--quiet','-c',str(W/(label+'.sha256'))],cwd=A,check=True)
i=int(sys.argv[1])
while i<int((W/'image_workers').read_text()):
    pair=claim()
    if pair is None:break
    if not work(*pair):break
