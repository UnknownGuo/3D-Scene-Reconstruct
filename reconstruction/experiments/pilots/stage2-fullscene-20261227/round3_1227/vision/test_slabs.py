from pathlib import Path
import hashlib,json,unittest,sys
X=Path(__file__).resolve().parents[1];P=X/'private';D=P/'slabs';load=lambda f:json.loads(f.read_text());H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
class Cells(unittest.TestCase):
 def test_actual(self):
  self.assertTrue((D/'records.json').is_file(),'no per-cell evidence');a=load(P/'water/records.json');src={(q['id'],*c)for q in a if not q['id'].startswith('H') for c in q['cells']};b=load(D/'records.json');self.assertEqual(len(b),len(src)*2);self.assertEqual(len(src),182)
  for cohort in 'AB':self.assertEqual({(q['patch'],*q['rc'])for q in b if q['cohort']==cohort},src)
  self.assertEqual(len({q['id']for q in b}),len(b));self.assertEqual(len({tuple(q['rc']) for q in b}),len(src))
  for key in src:
   u,v=[q for q in b if (q['patch'],*q['rc'])==key];self.assertEqual(u['xyz'],v['xyz']);self.assertEqual(len({x['sensor']for x in u['images']+v['images']}),6)
   for q in (u,v):
    self.assertEqual(len(q['images']),3);self.assertGreaterEqual(q['min_deg'],10);self.assertEqual(H(D/q['file']),q['sha256']);self.assertEqual(q['xyz'][:2],[key[2]*.5+.25,key[1]*.5+.25]);self.assertTrue(all(x['role']=='modeling'and x['ncc']>.5 and x['in_frame']and x['roundtrip']<.001 for x in q['images']))
if __name__=='__main__':unittest.main()
