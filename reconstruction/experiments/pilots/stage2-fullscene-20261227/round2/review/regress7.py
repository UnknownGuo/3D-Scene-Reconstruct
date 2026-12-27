"""Execute unmodified regression suites. Retain individual exit codes and per-case failures, never count these as a passing acceptance run."""
from core import *
import os,sys,subprocess,re

def evaluate7():
    for name in ('test_control7','test_visibility_ids7','test_zero7','test_portable5b','test_cert5','test_drape6'):
        root=Path('audit/negative7');root.mkdir(exist_ok=True);p=Path('review',name+'.py');env=os.environ.copy();env.pop('DRY6',None);fn=root/(name+'.log');run=subprocess.run([sys.executable,'-B',str(p)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);data=run.stdout;out=data.decode();fail=re.findall(r'^FAIL: ([^\n]+)',out,re.M);n=re.search(r'^Ran (\d+) tests?',out,re.M);req(n and ('ERROR:' not in out) and (run.returncode==0 or (run.returncode==1 and fail and 'FAILED (failures='+str(len(fail))+')'in out)),'unexpected '+name);cfg=dict(test=name,command='"$V" -B '+str(p),result=run.returncode,sha=sha(p),calls=int(n[1]),failures=len(fail),cases=fail)
        if not fn.exists():
            with fn.open('xb')as f:f.write(data)
            cfg['log']=sha(fn)
            with (root/(name+'.json')).open('x')as f:json.dump(cfg,f,sort_keys=True,indent=2)
        else:
            before=load(root/(name+'.json'));req({**cfg,'log':sha(fn)}==before,'changed negative baseline; do not overwrite')
        print(name,run.returncode,len(fail))
if __name__=='__main__':evaluate7()
