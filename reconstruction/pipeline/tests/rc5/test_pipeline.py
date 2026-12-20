from common import *
import unittest,tempfile,sqlite3
from replay import replay,exact_source,compare
from entry import development_gate,accept
from job_manifest import step,chain,trusted,STAGES
from stage_site import verify_db
class ReplayChecks(unittest.TestCase):
 def test_attempts_use_fresh_batch(self):
  with tempfile.TemporaryDirectory() as f:
   root=Path(f)/'run';cfg={'batch':'rc5-sample','weights':'a','split':'b','camera':'c'}
   k=exact_source(root,cfg);self.assertEqual(k,exact_source(root,cfg))
   for key in cfg:
    with self.assertRaises(ValueError):exact_source(root,dict(cfg,**{key:'changed'}))
 def test_interrupted(self):
  with tempfile.TemporaryDirectory() as f:
   def bad(w):
    save(w/'partial.json',dict(progress=1));raise RuntimeError('simulated outage')
   d=Path(f)
   with self.assertRaises(RuntimeError):step(d,'T05','seed',bad,lambda p:None)
   self.assertFalse((d/'T05').exists())
   self.assertEqual(len(list(d.glob('*.failure.json'))),1)
   dep='seed'
   for name in STAGES:
    dep=step(d,name,dep,lambda q:save(q/'receipt.json',dict(name=name)),lambda q:check(load(q/'receipt.json')['name']==name,'receipt'))
   self.assertEqual(chain(d,'seed'),dep)
   (d/'T08/receipt.json').write_text('truncated')
   with self.assertRaises(ValueError):chain(d,'seed')
 def test_db(self):
  with tempfile.TemporaryDirectory() as d:
   db=Path(d)/'db.db'
   with sqlite3.connect(str(db)) as conn:conn.execute('CREATE TABLE images(image_id integer, name text)')
   with self.assertRaises(sqlite3.DatabaseError):verify_db(db,['a','b'])
 def test_actual_replay_receipts(self):
  for site in SITES:
   r=work(site,'rc5-replay-01')
   dep=chain(r,sha(r/'source.json'),('fixture',)+STAGES[4:])
   a=load(r/'replay.json');self.assertEqual(a['dependency'],dep)
   self.assertEqual(len(a['checks']),15);self.assertTrue(all(a['checks'].values()))
   with self.assertRaises(ValueError):chain(r,sha(r/'source.json'))
 def test_independence(self):
  for site in SITES:
   q=load(work(site)/'split.json')
   self.assertTrue(q['sealed']);self.assertFalse(q['formal_ready'])
   self.assertFalse(set(x['rel_path'] for x in q['candidate'])&set(x['rel_path'] for x in freeze(site)['photos']))
   self.assertEqual(len(q['unregistered_dev'])+len(q['dev']),20)
   self.assertEqual(len(q['dev']+q['extra']),30)
 def test_site_gate(self):
  self.assertGreater(len(development_gate()),0)
  with self.assertRaises(ValueError):replay(SITES[0],'rc5-build-negative','fresh')
  self.assertFalse(work(SITES[0],'rc5-build-negative').exists())
  with self.assertRaises(ValueError):accept('rc5-dev')
 def test_wheel_and_layer_evidence(self):
  for site in SITES:
   for kind in ['trial','legacy_masks']:
    out=work(site)/kind
    receipt=load(out/'reopen.json');self.assertEqual(receipt['fail'],[])
    self.assertEqual(sha(out/'UNACCEPTED.blend'),receipt['sha'])
    self.assertLessEqual(receipt['max_faces'],20000)
    self.assertEqual(receipt['objects'],receipt['traced'])
    self.assertTrue(all(q['blend']==receipt['sha'] for q in load(out/'views.json')))
    a=np.load(out/'surface.npz');b=np.load(out/'terrain.npz')
    self.assertFalse(np.any((a['src']>0)&(b['src']>0)))
  self.assertEqual(load(work('b_block')/'trial/objects.json')['over_limit'],2)
  self.assertEqual(load(work('village_farm')/'trial/surface.json')['zero_to'],[568,0,0])
