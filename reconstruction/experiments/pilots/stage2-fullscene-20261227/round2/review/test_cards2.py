from core import *
import unittest
class Images(unittest.TestCase):
 def test_link(self):
  d=Path(os.environ['CARDS']);self.assertTrue((d/'registry.json').is_file(),'not captured');rows=load(d/'registry.json');self.assertEqual(len({x['key']for x in rows}),len(load(d/'requests.json')));self.assertEqual({x['site']for x in rows},set(sites));self.assertEqual({x['key']:x['pose_hash']for x in load('private/fixed/registry.json')},{x['key']:x['pose_hash']for x in rows if not x.get('feature')})
  for a in rows:
   self.assertTrue(a.get('support_frame')is not False,a['key']);self.assertEqual(sha(d/'photo'/(a['key']+'.png')),a['photo_sha']);self.assertGreater(a['photo_ncc'],.75)
   for layer,root in [('before',Path('../integrated')),('after',Path('assembled_g2'))]:
    p=d/layer/(a['key']+'.json');self.assertTrue(p.exists(),str(p));q=load(p);self.assertEqual(q['registry_sha'],sha(d/'registry.json'));self.assertEqual(q['sha256'],sha(p.with_suffix('.png')));self.assertEqual(q['pose_hash'],a['pose_hash']);self.assertEqual(q['model_sha'],sha(root/a['site']/'model.blend'));self.assertEqual(q['rt_sha'],sha(root/a['site']/'rt/manifest.json'));self.assertEqual(q['script'],sha('review/render.py'));self.assertLess(q['max_KRT_px'],.05)
if __name__=='__main__':unittest.main()
