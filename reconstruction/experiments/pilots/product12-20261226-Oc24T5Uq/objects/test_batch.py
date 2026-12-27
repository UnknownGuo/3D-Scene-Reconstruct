"""End-to-end run isolation and collision witness on real architecture packets plus synthetic injected errors."""
import tempfile,unittest,subprocess
from support import *
import batch
class Batch(unittest.TestCase):
 def test_target_guard(self):
  for suffix in ['out/extra','qa/extra','library/extra','../../unapproved','runs/cmp01']:
   with self.assertRaises((ValueError,FileExistsError)):batch.target(E/suffix)
 def test_subscene(self):
  r=load(E/'runs/smoke02/run.json')
  self.assertTrue(r['complete'] and r['passed'] and r['objects_identical'])
  self.assertEqual(r['generated'],[load(E/'bridges.json')[0]['site']])
  c=load(E/'runs/cmp01/comparison.json')
  self.assertTrue(c['identical'])
  self.assertEqual(len(c['sites']),7)
 def test_injected_batch(self):
  s=load(E/'bridges.json')[0]['site'];b=P/'buildings/release_base/base'
  parent=E/'runs/smoke02/out'
  keys=[r['id']for r in load(b/s/'ready.json')['objects']if r['kind']=='building']
  bridge=load(E/'bridges.json')[0]['oid']
  probe=exchange.read(parent/s/(bridge+'.npz'),True)
  lo,hi=BBox(probe['v']);key=keys[0]
  v,f=prism(sh.box(*(lo[:2]-.5),*(hi[:2]+.5)),lo[2]-.5,hi[2]+.5)
  with tempfile.TemporaryDirectory(dir=E,prefix='negative_')as tmp:
   folder=Path(tmp)/'lod22';dest=Path(tmp)/'outcome'
   packet=exchange.put(folder,s,key,'building',v,f,'concrete','inferred')
   dump(folder/s/'ready.json',dict(site=s,objects=[dict(id=key,sha256=sha(packet))]))
   run=[sys.executable,'-B','batch.py','check','--dest',str(dest),'--objects',str(parent),'--buildings',str(b),'--overlay',str(folder),'--sites',s]
   q=subprocess.run(run,capture_output=True,text=True)
   self.assertEqual(q.returncode,1,q.stdout+q.stderr)
   result=load(dest/'run.json')
   self.assertTrue(result['complete'] and result['settled_clear'] and not result['lod22_clear'])
   data=load(dest/'qa/cross/lod22'/(s+'.json'))
   self.assertEqual(data['affected_replacements'],[key])
   self.assertTrue(any(h['part']==bridge for h in data['hits']))
   before=sha(dest/'run.json')
   self.assertEqual(subprocess.run(run,capture_output=True).returncode,2)
   self.assertEqual(sha(dest/'run.json'),before)
   new=Path(tmp)/'missing';run[run.index(str(dest))]=str(new)
   run.append(next(site for site in SITES if site!=s))
   self.assertEqual(subprocess.run(run,capture_output=True).returncode,2)
   self.assertFalse(load(new/'run.json')['complete'])
if __name__=='__main__':unittest.main()
