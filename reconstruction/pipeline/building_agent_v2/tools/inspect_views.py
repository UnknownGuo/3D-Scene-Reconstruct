"""Independent read-only review views. Never modify a job or send a render to the runtime."""
from pathlib import Path
import sys,os,json,re,hashlib
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
from isolate import read,sha,run
from bridge import model
os.umask(0o077)
def render(job,rev,name,mode):
    j=root/'runs'/job
    f=model(j,rev)
    folder=root/'checks'/job/rev/(mode+'-'+hashlib.sha256(name.encode()).hexdigest()[:12])
    if not (folder/'render.png').exists():
        run('render',j/'input',folder,['/in','/model.blend','/out',name,mode],model=f,timeout=150)
    assert read(folder/'render.json')['view']==name
    return folder/'render.png'

def review(job,rev,check):
    assert re.fullmatch(r'[a-zA-Z0-9][\w-]{0,62}',job)
    j=root/'runs'/job
    if rev=='selected':rev=read(j/'delivery.json')['rev']
    f=model(j,rev)
    if check:
        views=[(x,'textured') for x in check]
    elif rev=='base':
        views=[('orbit:235:26','clay')]
    else:
        views=[('orbit:235:26','textured'),('orbit:235:26','clay'),('orbit:55:28','textured')]
    for v,mode in views:
        print(render(job,rev,v,mode),flush=True)
if __name__=='__main__':review(sys.argv[1],sys.argv[2],sys.argv[3:])
