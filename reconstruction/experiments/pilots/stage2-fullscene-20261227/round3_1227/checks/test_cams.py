from pathlib import Path
import json,sys,hashlib,unittest,math
from PIL import Image
X=Path(__file__).resolve().parents[1];B=X.parent/'round2';load=lambda p:json.loads(p.read_text());h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();d=X/'private'/sys.argv[1];keys=sys.argv[3:];base=X/sys.argv[2];sys.argv[1:]=[]
class Cameras(unittest.TestCase):
 def test_bindings(self):
  ref={t['key']:(t,B/'private'/group)for group in ('clean5','clean_attach5')for t in load(B/'private'/group/'registry.json')};self.assertTrue(set(keys));self.assertEqual(set(k.stem for k in (d/'model').glob('*.png')),set(keys))
  for k in keys:
   with self.subTest(view=k):
    t,src=ref[k];p=d/'model'/(k+'.png');z=load(p.with_suffix('.json'));q=load(src/'after'/(k+'.json'));self.assertEqual(z['pose_hash'],t['pose_hash']);self.assertEqual(z['registry_sha'],h(d/'registry.json'));self.assertEqual(q['model_sha'],h(B/'assembled_d5'/t['site']/'model.blend'));self.assertEqual(q['sha256'],h(src/'after'/(k+'.png')));self.assertEqual(z['model_sha'],h(base/t['site']/'model.blend'));self.assertEqual(z['sha256'],h(p));self.assertLess(z['max_KRT_px'],.05);self.assertEqual(t['photo_sha'],h(src/'photo'/(k+'.png')));self.assertEqual(z['script'],h(X/'checks/readcam.py'))
    for name in ('samples','seed','exposure','K','pose_hash','denoise','engine','backend'):self.assertEqual(z[name],q[name])
    with Image.open(p)as img:self.assertEqual(list(img.size),t['size']);self.assertGreater(sum(b-a for a,b in img.getextrema()),0)
if __name__=='__main__':unittest.main()
