from job_manifest import *
from stage_site import *
def prep(s,b):
 r=work(s,b);r.mkdir(exist_ok=True)
 t=work(s)/'split.json';sp=load(t);check(sp['sealed'] and sp['freeze_hash']==sha(P/cfg(s)['freeze_path']),'frozen split')
 md={n:q['sha256'] for n,q in model(s).items()}
 conf=dict(batch=b,site=s,input=md,roi=rect(s),freeze=sp['freeze_hash'],split=sha(t),cfg=sha(P/f'configs/site_{s}.json'),code={k:sha(Path(__file__).parent/k) for k in ['preflight.py','stage_site.py','job_manifest.py','geometry.py','common.py']},seed=73,status='T05 development replay only')
 src=r/'source.json'
 if src.exists():check(load(src)==conf,'change batch on drift')
 else:save(src,conf)
 def verify(q):
  verify_db(q/'db.db',md);a=load(q/'metrics.json');m=load(q/'stage/name_map.json');check(len(m)==a['n'] and all(sha(q/'stage/images'/k)==md[n] for k,n in m.items()),'binding')
 step(r,'T05',sha(src),lambda w:sparse(s,w,md),verify)
 print('T05',s,load(r/'T05/metrics.json')['n'],flush=True)
if __name__=='__main__':
 for s in sys.argv[2:] or SITES:
  try:prep(s,sys.argv[1])
  except Exception:traceback.print_exc();sys.exit(1)
