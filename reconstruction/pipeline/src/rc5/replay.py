"""Transactional replay. Each step runs against explicitly mounted verified dependencies.
Development fixtures are distinguishable from fresh formal inputs and cannot be promoted.
"""
from entry import *
from contextlib import contextmanager
import shutil,os,fcntl
from geometry import depth,pc
from vote3d import run as vote
from t08_fuse import estimate
from shore import refine
from t09_terrain import run as terrain
from t09_backtest import test as windows
from t10_objects import run as assemble
from assessment import strict
def exact_source(r,conf):
 p=r/'source.json'
 if r.exists():
  check(p.is_file() and load(p)==conf,'uncertified or incompatible batch')
 else:
  r.mkdir();save(p,conf)
 return sha(p)
def recipe(s,b,kind):
 check(b.startswith('rc5-replay-') if kind=='diagnostic' else b.startswith('rc5-build-'),'wrong run namespace')
 md={n:q['sha256'] for n,q in model(s).items()}
 allowed(s,list(md),md,'model')
 src=dict(site=s,batch=b,kind=kind,roi=rect(s),freeze=sha(P/cfg(s)['freeze_path']),config=sha(P/f'configs/site_{s}.json'),input=md,code=files(HERE),protocol=sha(P/'configs/rc5/protocol.json'),library=files(P/'assets/vehicles'),seed=73)
 if kind=='diagnostic':
  dev=work(s);a=load(dev/'split.json')
  check(a['sealed'] and src['freeze']==a['freeze_hash'],'split drift')
  src.update(receipt=sha(dev/'development_receipt.json'),split=sha(dev/'split.json'))
 else:
  src.update(environment=inventory())
 return src
def fixture(s,out):
 dev=work(s);receipt=load(dev/'development_receipt.json');source=load(dev/'dev_input.json')
 d,mp,c,dp=dense(s,dev);sp=load(dev/'split.json');names=sp['dev']+sp['extra'];check(len(names)==len(set(names))==30,'sample')
 check(source['split']==sha(dev/'split.json') and sha(dev/'dev_input.json')==receipt['raw_geometry'],'geometry digest')
 check(len(set(mp.values()))==len(mp) and all(n in mp for n in names),'unbound image')
 known={str(P/line[66:]):line[:64] for line in (P/'releases/audit-v4-1219/hashes.sha256').read_text().splitlines()}
 def copy(p,t,expected):
  check(sha(p)==expected,'changed fixture')
  t.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(p,t)
  check(sha(t)==expected,'incomplete copy')
 save(out/'stage/name_map.json',mp);save(out/'split.json',dict(dev=sp['dev'],extra=sp['extra']))
 for q in sorted((d/'sparse').glob('*.bin')):copy(q,out/'dense/sparse'/q.name,known[str(q)])
 copy(c,out/'dense/fused.ply',known[str(c)])
 for n in mp:copy(d/'images'/n,out/'dense/images'/n,source['dense'][n])
 for n in names:
  dd=dp/(n+'.geometric.bin');copy(dd,out/'dense/depth_maps'/dd.name,known[str(dd)])
  for k in ('aux','seg'):
   f=Path(n).stem+'.npz';copy(dev/k/f,out/k/f,receipt['files'][k][f])
def basic_dense(w):
 rec=pc.Reconstruction(str(w/'dense/sparse'));mp=load(w/'stage/name_map.json')
 check({i.name for i in rec.images.values()}==mp.keys(),'camera-name mismatch')
 check((w/'dense/fused.ply').stat().st_size>200,'missing fused cloud')
def import_dense(s,root,w):
 """Receive a separately audited Windows or Linux dense workspace."""
 src=root/'incoming';p=load(src/'handoff.json');m=load(root/'T05/stage/name_map.json')
 check(p['site']==s and p['source']==sha(root/'T05/manifest.json') and p['rc']==[0,0,0] and p['names']==m and p['host']==cfg(s)['dense_host'],'invalid T06 receipt')
 check(p['files']==files(src/'dense'),'partial dense receipt');shutil.copytree(src/'dense',w/'dense')
 d=w/'dense';got={f.name:sha(f) for f in (d/'images').glob('*.JPG')};check(got.keys()==m.keys(),'incomplete images')
 check({i.name for i in pc.Reconstruction(str(d/'sparse')).images.values()}==m.keys(),'registration mismatch')
 for n in m:
  a=depth(d/'stereo/depth_maps'/(n+'.geometric.bin'))
  check(np.isfinite(a).all() and (a>0).any() and (d/'stereo/normal_maps'/(n+'.geometric.bin')).is_file(),'depth or normal')
 save(w/'dense_input.json',dict(dense=got));save(w/'verified.json',p)
@contextmanager
def mounts(s,root,stage,fixture_mode,steps):
 batch='rc5-temp-'+str(os.getpid())+'-'+str(time.time_ns());w=work(s,batch);w.mkdir()
 sub=w/'trial';sub.mkdir();links=[]
 def bind(src,dest):
  check(src.exists() and not src.is_symlink() and not dest.exists(),'missing or colliding dependency')
  dest.symlink_to(src);links.append(dest)
 try:
  if fixture_mode:
   for name in ('dense','stage','seg','aux','split.json'):bind(root/'fixture'/name,w/name)
  else:
   bind(root/'T05/stage',w/'stage');bind(root/'T06/dense',w/'dense');bind(root/'T06/dense_input.json',w/'dense_input.json')
   for q,k in [('T07seg','seg'),('T07aux','aux')]:
    if q in steps:bind(root/q/k,w/k)
  for prev in steps:
   if not (root/prev/'trial').is_dir():continue
   for f in (root/prev/'trial').iterdir():bind(f,sub/f.name)
  yield batch,w
 finally:
  for f in links:f.unlink(missing_ok=True)
  for p in w.iterdir():p.rename(stage/p.name)
  w.rmdir()
def compare(s,r):
 dev=work(s)/'trial';checks={}
 for k,f,fields in [('T07vote','votes',['indices','lab','num','valid','ref','aux']),('T08','surface',['src','z','body']),('T09','terrain',['src','z','water'])]:
  a=np.load(dev/(f+'.npz'));b=np.load(r/k/'trial'/(f+'.npz'))
  for t in fields:checks[f+'.'+t]=np.array_equal(a[t],b[t],equal_nan=True)
 for k,f in [('backtest','windows'),('T10','objects'),('reopen','mesh')]:
  checks[f]=load(dev/(f+'.json'))==load(r/k/'trial'/(f+'.json'))
 return checks
def replay(s,b,kind):
 check(kind in ('diagnostic','fresh'),'mode')
 if kind=='fresh':check(not development_gate(),'T07 joint release not authorized')
 root=work(s,b);conf=recipe(s,b,kind);dep=exact_source(root,conf)
 with (root/'.lock').open('a') as lock:
  fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  diag=kind=='diagnostic';seq=(('fixture',)+STAGES[4:]) if diag else STAGES
  for index,k in enumerate(seq):
   def launch(q):
    if k=='fixture':return fixture(s,q)
    if k=='T05':return sparse(s,q,conf['input'])
    if k=='T06':return import_dense(s,root,q)
    with mounts(s,root,q,diag,seq[:index]) as (tag,w):
     if k in ('T07aux','T07seg'):
      run([GP,'-B',HERE/'segment.py',s,tag,k],w/'gpu.log')
     if k=='T07vote':vote(s,'trial' if diag else 'full',tag)
     if k=='T07vote' and not diag:
      (w/'trial').rmdir();(w/'full').rename(w/'trial')
     if k=='T08':estimate(s,'trial',tag);refine(s,'trial',tag)
     if k=='T09':terrain(s,'trial',tag)
     if k=='backtest':windows(s,'trial',tag)
     if k=='T10':assemble(s,'trial',tag)
     if k in ('T11','reopen'):
      script='t11_build.py' if k=='T11' else 't11_verify.py'
      run([BL,'--background','--factory-startup','--disable-autoexec','--python-exit-code','1','-P',HERE/script,'--',s,tag,'trial'],w/'blender.log')
   def validate(q):
    if k=='fixture':return basic_dense(q)
    if k=='T05':
     verify_db(q/'db.db',conf['input']);check(load(q/'metrics.json')['n']==len(load(q/'stage/name_map.json')),'T05 count');return
    if k=='T06':check((q/'dense/fused.ply').stat().st_size>200,'no dense');return
    if k in ('T07seg','T07aux'):
     names=load(root/'T05/stage/name_map.json')
     check({p.stem for p in (q/('seg' if k=='T07seg' else 'aux')).glob('*.npz')}=={Path(n).stem for n in names},'partial T07')
     return
    a=q/'trial'/dict(T07vote='votes.npz',T08='surface.npz',T09='terrain.npz',backtest='windows.json',T10='objects.json',T11='UNACCEPTED.blend',reopen='reopen.json')[k]
    check(a.is_file() and a.stat().st_size>0,'no product')
    if k=='backtest':check(len(load(a))==90,'coverage count')
    if k=='T09':
     v=np.load(a);strict(v['z'][v['src']>0])
    if k=='reopen':
     j=load(a);check(j['fail']==[] and j['traced']==j['objects'] and j['sha']==sha(root/'T11/trial/UNACCEPTED.blend'),'reopen failure')
   dep=step(root,k,dep,launch,validate);print('verified',s,k,flush=True)
  if diag:
   checks=compare(s,root);save(root/'replay.json',dict(kind=kind,checks=checks,dependency=dep))
   check(all(checks.values()),'determinism regression')
if __name__=='__main__':
 for site in sys.argv[3:] or SITES:replay(site,sys.argv[2],sys.argv[1])
