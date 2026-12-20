"""One controlled entrance. Development jobs cannot change the acceptance ledger."""
from job_manifest import *
from stage_site import *
import argparse, os, sys, shutil
HERE=Path(__file__).parent
BL=Path(os.environ.get('RECON_BLENDER',shutil.which('blender') or 'blender'))
GP=Path(os.environ.get('RECON_SEG_PYTHON',os.environ.get('RECON_PYTHON',sys.executable)))
COL=Path(os.environ.get('RECON_COLMAP',shutil.which('colmap') or 'colmap'))
def run(cmd,log):
 with open(log,'ab') as f:
  subprocess.run(list(map(str,cmd)),cwd=P,stdout=f,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1'))
def inventory():
 ck=Path(os.environ.get("RECON_SAM2",P/"assets/sam2/sam2.1_hiera_large.pt")).expanduser()
 hf=Path(os.environ.get('HF_HOME',Path.home()/'.cache/huggingface'))/'hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb'
 files0=[ck,COL,BL,*sorted(hf.glob('*')),*sorted((P/'assets/vehicles').glob('*')),*sorted((P/'assets/ade').glob('*'))]
 return {'sources':files(HERE),'assets':{str(k):sha(k) for k in files0 if k.is_file()},'configs':{str(k):sha(k) for k in [*sorted((P/'configs').glob('*.json')),*sorted((P/'configs/rc5').glob('*'))] if k.is_file()},'versions':[subprocess.check_output([str(p),'-c','import importlib.metadata as m;print(chr(10).join(sorted(d.name+chr(61)*2+d.version for d in m.distributions())))'],text=True).splitlines() for p in (Path(sys.executable),GP)],'modeling_only':True,'seed':73}
def development_gate():
 failures=[]
 for s in SITES:
  r=work(s);o=r/'trial';mesh=load(o/'reopen.json');q=load(o/'objects.json')
  if mesh['fail'] or mesh['traced']!=mesh['objects'] or mesh['sha']!=sha(o/'UNACCEPTED.blend'):failures.append((s,'T11 artifact integrity'))
  if mesh['missing']:failures.append((s,'T10 unresolved classes',mesh['missing']))
  if q['over_limit'] or q['car_pairs']:failures.append((s,'T10 wheel residual or intersections'))
  if q['flagged'] or q['rejected']:failures.append((s,'T10 unresolved candidate audit'))
  if not load(r/'split.json')['formal_ready']:failures.append((s,'T02 independent review pending, keep sealed'))
  if not (r/'reference_checked.json').exists():failures.append((s,'T03 and T07 independent reference absent'))
  if not (r/'sections_checked.json').exists():failures.append((s,'T08 and T09 shore and terrain review pending'))
 if not load(P/'configs/rc5/protocol.json')['formal_locked']:failures.append(('global','T03 formal parameters not locked'))
 return failures
def review():
 # Validate saved sparse artifacts and all detector inputs before emitting the development receipt.
 for s in SITES:
  root=work(s);b=work(s,'rc5-sparse01');t=load(b/'source.json')
  check(t['site']==s and t['freeze']==sha(P/cfg(s)['freeze_path']) and t['split']==sha(root/'split.json'),'manifest drift')
  trusted(b/'T05',sha(b/'source.json'))
  verify_db(b/'T05/db.db',t['input'])
  for p,h in zip(allowed(s,list(t['input']),t['input'],'model'),t['input'].values()):check(sha(p)==h,'source changed')
  out=root/'trial';x=load(root/'split.json');sp=x['dev']+x['extra']
  check(set(load(out/'summary.json')['per_frame'][j]['name'] for j in range(30))==set(sp),'changed inputs')
  check(len(load(out/'windows.json'))==90,'missing windows')
  check(sha(out/'UNACCEPTED.blend')==load(out/'reopen.json')['sha'],'incorrect blend')
  save(root/'development_receipt.json',dict(site=s,role='diagnostic',created=now(),split=t['split'],sparse=sha(b/'T05/manifest.json'),files={folder:files(root/folder) for folder in ['trial','seg','aux','trials','legacy_masks']},raw_geometry=sha(root/'dev_input.json')))
 saved=dict(checked=now(),development_failures=development_gate(),scope='development only',environment=inventory(),sites={s:sha(work(s)/'development_receipt.json') for s in SITES})
 save(P/'releases/rc5-dev/development.json',saved)
def accept(b):
 check(b not in ('rc5-dev','rc5-sparse01'),'development batch')
 errors=development_gate()
 if errors:
  save(P/'releases/rc5-dev/blocked.json',dict(time=now(),reasons=errors,requested=b,opened=0))
  raise ValueError('formal release blocked before independent image access')
 for s in SITES:
  r=work(s,b);chain(r,sha(r/'source.json'))
 print('Complete stage receipts. Independent review is a separate, sealed procedure.')
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('task',choices=['review','check-release','sparse','diagnose','replay','fresh'])
 parser.add_argument('--batch',default='rc5-dev');parser.add_argument('--site',choices=SITES)
 a=parser.parse_args()
 if a.task in ('replay','fresh'):
  from replay import replay
  for site in ([a.site] if a.site else SITES):replay(site,a.batch,'diagnostic' if a.task=='replay' else 'fresh')
 elif a.task=='check-release':accept(a.batch)
 elif a.task=='review':review()
 elif a.task=='sparse':
  from preflight import prep
  check(a.batch!='rc5-dev','use a fresh sparse batch')
  for s in ([a.site] if a.site else SITES):prep(s,a.batch)
 else:
  check(a.batch=='rc5-dev','development inputs only')
  print(json.dumps(development_gate(),ensure_ascii=False,indent=1))
