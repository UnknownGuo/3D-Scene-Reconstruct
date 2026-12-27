from core import *
from pathlib import Path
import unittest,sys
X=Path(__file__).resolve().parents[1];A=X/'matched9';B=X/'matched_replay9';codes={str(p.relative_to(X)):sha(p) for p in sorted((X/'join').glob('*.py'))}
class Replay(unittest.TestCase):
 def test_exact(self):
  a={};n=0
  for s in sites:
   r=A/s;t=B/s;self.assertTrue((t/'rt/manifest.json').is_file(),'missing aligned replay');q=load(r/'geometry.json');w=load(t/'geometry.json');self.assertEqual(q['receipts'],w['receipts']);self.assertEqual(q['selected'],w['selected']);self.assertEqual(sha(t/'delta.json'),sha(r/'delta.json'));self.assertEqual(sha(t/'model.blend'),w['display']);self.assertEqual(sha(r/'model.blend'),q['display']);n+=len(w['selected']);a[s]={}
   for label in ['rt','welded/rt']:
    def files(root):return {str(p.relative_to(root)):sha(p)for p in (root/label).rglob('*')if p.is_file()and p.name!='manifest.json' and '__pycache__'not in p.parts}
    left=files(r);right=files(t);self.assertTrue(len(left)>10);self.assertEqual(left,right);m=load(r/label/'manifest.json');l=load(t/label/'manifest.json');self.assertEqual(m['objects'],l['objects']);self.assertEqual(m['face_hash'],l['face_hash']);self.assertEqual(m['terrain'],l['terrain']);self.assertEqual(m['material_names'],l['material_names']);self.assertEqual(m['split_entities'],l['split_entities']);a[s][label]=dict(primary=sha(r/label/'manifest.json'),replay=sha(t/label/'manifest.json'),files=len(left))
  self.assertEqual(n,152);save(X/'assess8/aligned_replay.json',dict(by=a,paired=n,code=codes,files=sum(q['files']for u in a.values()for q in u.values()),scope='Reopened rebuilt display and re-exported corridor meshes. Original joined8 pre-repair split + welded RT as locked inputs; not an independent raw-image rerun. Tested RT bodies except manifests; links and original manifests differ.'))
if __name__=='__main__':unittest.main()
