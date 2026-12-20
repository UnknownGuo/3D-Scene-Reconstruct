from common import *
import subprocess,traceback,sqlite3
STAGES=('T05','T06','T07aux','T07seg','T07vote','T08','T09','backtest','T10','T11','reopen')
def files(d):
 check(d.is_dir() and not d.is_symlink(),'directory')
 allfiles=sorted(d.rglob('*'));check(not any(f.is_symlink() for f in allfiles),'aliased file')
 return {str(p.relative_to(d)):sha(p) for p in allfiles if p.is_file()}
def trusted(d,dep):
 p=d/'manifest.json';check(p.is_file() and not p.is_symlink(),'missing stage')
 m=load(p);check(m['dependency']==dep and m['exit']==0,'dependency mismatch')
 f=files(d);f.pop('manifest.json');check(len(f) and f==m['outputs'],'unverified output')
 return sha(p)
def chain(d,dep,stages=STAGES):
 for k in stages:dep=trusted(d/k,dep)
 return dep
def step(root,k,dep,run,verify):
 path=root/k
 if path.exists():return trusted(path,dep)
 tmp=root/('.'+k+str(time.time_ns()));tmp.mkdir()
 try:
  start=now();rc=run(tmp);check(rc in (None,0),'exit')
  verify(tmp)
  f=files(tmp);check(len(f)>0,'no product')
  save(tmp/'manifest.json',dict(start=start,end=now(),stage=k,dependency=dep,exit=0,outputs=f))
  tmp.rename(path);return trusted(path,dep)
 except Exception as e:
  save(root/(tmp.name+'.failure.json'),dict(step=k,error=str(e),trace=traceback.format_exc(),status='invalid',time=now()))
  raise
