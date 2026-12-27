from core import *
from pathlib import Path
from collections import Counter
import sys,shutil,subprocess,os,time,json
X=Path(__file__).resolve().parents[1];D=X/sys.argv[1];D.mkdir(exist_ok=False);out=D/'private';out.mkdir();V=D/'vision';V.mkdir();keys=set();count=Counter();stage=Counter();rows=Counter({s:0 for s in sites});touch=Counter();files={};flags={};scripts={};results=['initial/bound_gpt-6.2-sol.json','initial/survey/bound.json','initial/survey/confirmation.json','initial/complement/morphology.json','facades/bound.json','slabs/bound.json'];outputs=['private/'+k for k in results]+['vision/'+k+'.json'for k in ['water','zones','secondary']];pat={'initial','facades','slabs'}
for sub in sorted(pat):
 for p in sorted((X/'private'/sub).rglob('*')):
  if not p.is_file()or p.suffix not in ('.py','.json','.png','.txt'):continue
  dest=p.relative_to(X);q=D/dest
  if str(dest)in outputs:continue
  q.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(p,q);assert sha(p)==sha(q)
  if p.name!='receipt.json':continue
  v=load(p);k=v['key'];assert k==p.parent.name and k not in keys and v['model_line']=='gpt-6.2-sol' and v['exit']==0;keys.add(k);assert sha(p.with_name('answer.txt'))==v.get('raw',v.get('response'));files[k]=sha(p)
  if 'request'in v: names=[v['request']['site']]
  elif sub=='facades':names=[item['id'].split('/')[0]for item in v['job']['rows']]
  else:names=['reservoir']*len(v['answers'])
  assert set(names)<=set(sites);touch.update(set(names));rows.update(names);what='water' if set(names)=={'reservoir'} else 'building';count[what]+=1;stage[sub]+=1
for name in ['tiles','facades','receipt','test_facades','test_tiles']:
 f=Path('private')/(name+'.py');shutil.copyfile(X/f,D/f)
for name in ['decisions','zones','secondary','test_zones','test_secondary']:
 f=Path('vision')/(name+'.py');shutil.copyfile(X/f,D/f)
for p in D.rglob('*.py'):scripts[str(p.relative_to(D))]=sha(p);assert sha(X/p.relative_to(D))==sha(p)
assert len(keys)==80 and not any((D/p).exists()for p in outputs);env=dict(os.environ,PATH='/nonexistent',PYTHONDONTWRITEBYTECODE='1',HOME=str(D));assert not shutil.which('codex',path=env['PATH'])
def run(cwd,cmd,expect=True):
 row=subprocess.run([sys.executable,'-B',*cmd.split()],cwd=cwd,env=env,text=True,capture_output=True,timeout=110);msg=row.stdout+row.stderr;print(cmd,row.returncode,msg[-190:] if expect else 'cache rejection',flush=True)
 if expect:assert row.returncode==0 and 'LIVE ' not in msg,msg[-930:];flags[cmd]=row.returncode
 else:assert row.returncode and ('AssertionError'in msg or 'cache' in msg.lower()),msg[-130:]
for c in ['receipt.py gpt-6.2-sol offline','panel.py offline','check_water.py offline','type_water.py offline']:run(out/'initial',c)
for c in ['tiles.py offline','facades.py offline','test_tiles.py','test_facades.py']:run(out,c)
for name in ['decisions','zones','secondary','test_zones','test_secondary']:run(Path.cwd(),str(V/(name+'.py')))
proof={p:sha(D/p)for p in outputs};assert all(h==sha(X/p)for p,h in proof.items());x=next((out/'facades').rglob('answer.txt'));b=x.read_bytes();x.write_bytes(b+' '.encode());run(out,'facades.py offline',False);x.write_bytes(b);run(out,'facades.py offline');assert sha(x)==load(x.with_name('receipt.json'))['response']
for p in out.rglob('receipt.json'):assert sha(p)==files[p.parent.name] and sha(p)==sha(X/p.relative_to(D))
facts=dict(tickets=len(keys),files=files,counts=count,stages=stage,outputs=proof,per_scene=rows,calls_involving=touch,scripts=scripts,exitcodes=flags,corrupted_answer_rejected=True,scope='Original lossless PNG bytes locked; each page must also match reconstructed pixels; results not copied.');save(X/'assess8/rerun.json',facts);print('COLD',count,rows,touch)
