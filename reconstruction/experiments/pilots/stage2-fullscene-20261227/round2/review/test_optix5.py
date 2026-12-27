from core import *
import unittest
class CloseEvidence(unittest.TestCase):
 def test_pairs(self):
  for cards in ['private/clean5','private/clean_attach5']:
   d=Path(cards);self.assertTrue((d/'registry.json').exists(),'no native view capture');rows=load(d/'registry.json');self.assertEqual(len(load(d/'requests.json')),len(rows));self.assertTrue(rows)
   for x in rows:
    with self.subTest(key=x['key']):
     self.assertEqual(sha(d/'photo'/(x['key']+'.png')),x['photo_sha']);self.assertEqual(x['role'],'modeling');self.assertGreater(x['photo_ncc'],.75);self.assertNotEqual(x.get('support_frame'),False)
     for layer,src in [('before',Path('../integrated')),('after',Path('assembled_d5'))]:
      root=src/x['site'];p=d/layer/(x['key']+'.json');self.assertTrue(p.exists());a=load(p);self.assertEqual(a['sha256'],sha(p.with_suffix('.png')));self.assertEqual(a['pose_hash'],x['pose_hash']);self.assertEqual(a['model_sha'],sha(root/'model.blend'));self.assertEqual(a['rt_sha'],sha(root/'rt/manifest.json'));self.assertEqual(a['registry_sha'],sha(d/'registry.json'));self.assertEqual(a['script'],sha('review/optix5.py'));self.assertEqual(a['samples'],64);self.assertFalse(a['denoise']);self.assertLess(a['max_KRT_px'],.05);self.assertEqual(a['backend'],'OPTIX');self.assertEqual(a['seed'],75)
if __name__=='__main__':unittest.main()
