"""Post-run reviewer. This has no route back into the model's inputs."""
from pathlib import Path
import sys,os,json,subprocess,re
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
import isolate
from isolate import read,sha,write,run
from bridge import model
os.umask(0o077)
def check(job,rev):
    assert re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,62}',job)
    j=root/'runs'/job
    if rev=='selected':
        delivery=read(j/'delivery.json');rev=delivery['rev']
        d=j/delivery['folder']; report=read(d/'assembly.json')
        assert report['reopened'] and report['changed_neighbors']==[] and report['ok']
        assert sha(d/'Context.blend')==report['context_sha256']==delivery['context_sha256']
        assert sha(d/'Building.blend')==delivery['sha256']==sha(model(j,rev))
    blend=model(j,rev)
    d=root/'checks'/job/rev
    if not (d/'probe.json').exists():
        isolate.HOME=root/'tools'
        run('probe',j/'input',d,[],model=blend,timeout=180)
    probe=read(d/'probe.json')
    print(job,rev,{k:v for k,v in probe.items() if k not in ('objects','materials','note')},len(probe['materials']))
    if rev!='base' and (read(j/rev/'audit.json')['visible_detail_count']>0) and not (d/'edit/probe.json').exists():
        subprocess.run(['python3','-B',str(root/'tests/test_scene.py'),'probe',str(blend),str(d/'edit')],check=True)
if __name__=='__main__':check(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'selected')
