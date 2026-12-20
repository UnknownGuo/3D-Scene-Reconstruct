"""Development-only repeat, reusing the approved registered frames, frozen surface domain,
and retained SAM masks. Recompute votes and every stage through mesh inputs.
Do not change the sealed inputs, RC5 results, or any of the three working models."""
import tempfile,sys,os
from pathlib import Path
import core
from core import sites,load,save,sha,P,np,hashlib
from contextlib import redirect_stdout
import importlib
def check(s):
 src=core.base(s)/'v5-01'
 domain=load(src/'domain.json')
 assert sha(src/'grid.npz')==domain['grid'] and sha(src/'plane.npz')==domain['plane']
 assert hashlib.sha256(np.load(src/'plane.npz')['e'].tobytes()).hexdigest()==domain['e_sha']
 assert len(domain['views'])==len(set(domain['views']))
 hashes={n:h for n,h,*_ in load(src/'evidence.json')['frames']}
 assert set(hashes)==set(domain['views'])
 for n,h in hashes.items():assert h==sha(src/'seg'/(Path(n).stem+'.npz'))
 memo={}
 with tempfile.TemporaryDirectory(dir=P/'releases/v5-01',prefix='repeat-') as path:
  global dest
  root=Path(path);dest=root
  for n in ['plane.npz','grid.npz','depth.npz','domain.json','seg']:(root/n).symlink_to(src/n)
  for mod,entry in [('evidence','vote'),('water','run'),('terrain','run'),('fit','run'),('objects','run'),('cars','run'),('seat','run'),('align','run'),('make_mesh','mesh')]:
   # Only these development modules are redirected, by an isolated process.
   mod=importlib.import_module(mod)
   getattr(mod,entry)(s)
  for name in ['evidence.json','water.json','land.json','test.json','windows.json','vehicle_audit.json','inventory.json','rigid.json','chassis.json','evidence.npz','water.npz','land.npz','solids.npz']:
   p=src/name;q=root/name
   if p.suffix=='.json':
    same=load(p)==load(q)
   else:
    with np.load(p) as a,np.load(q) as b:
     same=set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k],equal_nan=a[k].dtype.kind in 'fc') for k in a.files)
   print('CHECK',s,name,same,flush=True);memo[name]=same
  assert np.array_equal(np.load(root/'water.npz')['w'],np.load(P/'releases/v5-01/before_shore'/s/'factor.npz')['final'])
  assert not any(p.is_symlink() for p in root.glob('*.json') if p.name!='domain.json')
 save(P/'releases/v5-01'/('repeat-'+s+'.json'),memo)
 assert all(memo.values()),(s,memo)
if __name__=='__main__':
 if len(sys.argv)!=2 or sys.argv[1] not in sites:raise SystemExit('specify one modeling site')
 def redirect(s):
  assert s==sys.argv[1]
  return dest
 # Bind the scratch root once, before downstream modules import the helper.
 core.folder=redirect
 check(sys.argv[1])
