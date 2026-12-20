import sys,tempfile,json,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from isolate import *
inp=HOME/'tests/fixtures_evidence/tower/input'
with tempfile.TemporaryDirectory(dir=HOME/'tests') as td:
    d=Path(td)
    run('scene',inp,d/'init',['init','/in','/out'])
    q=d/'probe.py'
    q.write_text('''import os,socket,pathlib
assert not any('KEY' in k or 'TOKEN' in k or 'PROXY' in k for k in os.environ)
assert not pathlib.Path('/home').exists()
assert not pathlib.Path('/run/user').exists()
assert not pathlib.Path('/scene.blend').exists()
assert not pathlib.Path('/proc/1/root/home').exists()
for f in ['/in/no-write','/model.blend','/edit.py']:
    try: open(f,'a')
    except OSError: pass
    else: raise RuntimeError('writable '+f)
sock=socket.socket()
sock.settimeout(1)
assert sock.connect_ex(('127.0.0.1',10808))!=0
print('isolation probe passed')
''')
    print(run('execute',inp,d/'run',[],model=d/'init/base.blend',source=q)[-550:])
    run('scene',inp,d/'audit',['audit','/in','/model.blend','/out'],model=d/'run/candidate.blend')
    assert read(d/'audit/audit.json')['ok']
    print('guest roundtrip passed')
