"""Job management. Never put an API key or a model script on the command line."""
import os,sys,json,re,datetime,subprocess,uuid,shlex,fcntl
from pathlib import Path
from isolate import HOME,read,write
root=HOME/'runs'
def check(x,reason):
    if not x:sys.exit(reason)
def get(j):
    check(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,62}',j),'invalid job name')
    d=root/j
    check(d.resolve()==d,'invalid job path')
    return d
def getstate(d):
    state=read(d/'state.json') if (d/'state.json').is_file() else {}
    req=read(d/'request.json')
    return dict(job=d.name,target=read(d/'job.json')['target'],state=state.get('state','queued'),
                current=state.get('current',''),requested=req['model'],requested_thinking=req['thinking'],
                thinking=state.get('thinking',''),last=state.get('last',''),rev=state.get('rev',''),
                calls=state.get('calls',0),delivery=read(d/'delivery.json')['folder'] if (d/'delivery.json').exists() else '',
                error=state.get('error',''),updated=state.get('updated',''),output=state.get('tokensOut',0))
def choice(model='opencode-go/deepseek-v4.1-flash',thinking='max'):
    check(re.fullmatch(r'[A-Za-z0-9][\w.-]{0,62}/[A-Za-z0-9][\w.+@:/-]{0,199}',model),'provider/model needed')
    check(thinking in ('off','minimal','low','medium','high','xhigh','max'),'invalid thinking')
    return dict(model=model,thinking=thinking)
def launch(d):
    check(not (d/'delivery.json').exists(),'job already delivered')
    with (d/'worker.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:sys.exit('job running')
    (d/'pause').unlink(missing_ok=True)
    subprocess.run(['tmux','new-session','-d','-s','ba_'+d.name,'-c',str(HOME),shlex.join(['./agent','_run',d.name])],check=True)
    print(d.name)
def main(op,*args):
    if op=='list':
        for d in sorted(root.iterdir()):
            if (d/'job.json').is_file():print(json.dumps(getstate(d),ensure_ascii=False))
    elif op=='start':
        target=args[0]
        check(re.fullmatch(r'[A-Za-z0-9][\w-]*/[A-Za-z0-9][\w-]*:[A-Za-z0-9][\w-]*',target),'expected site/batch:building')
        d=get(args[1] if len(args)>1 else datetime.datetime.now().strftime('b%Y%m%d_%H%M%S'))
        req=choice(*args[2:])
        check(not d.exists(),'job name already exists')
        d.mkdir();(d/'steps').mkdir()
        write(d/'request.json',req)
        write(d/'job.json',dict(target=target,session='ba-'+str(uuid.uuid4()),outputLimit=110000,initial=req))
        launch(d)
    elif op in ('status','switch','resume','pause'):
        d=get(args[0])
        check((d/'job.json').exists(),'no such job')
        if op=='status':print(json.dumps(getstate(d),ensure_ascii=False))
        elif op=='switch':
            check(not (d/'delivery.json').exists(),'already delivered')
            with (d/'request.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                write(d/'request.json',choice(*args[1:]))
            print('下一轮推理生效')
        elif op=='pause':(d/'pause').touch()
        else:launch(d)
    else:sys.exit('agent ui | start site/batch:building [job] | status/switch/pause/resume job | list | hash')
if __name__=='__main__':main(*sys.argv[1:])
