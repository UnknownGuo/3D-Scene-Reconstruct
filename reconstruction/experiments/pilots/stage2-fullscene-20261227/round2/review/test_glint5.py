from core import *
import unittest
class FirstHit(unittest.TestCase):
 def test_whites(self):
  f=Path('audit/glint5.json');self.assertTrue(f.exists(),'no first-hit audit of clipped pixels');a=load(f);t=Path('private/clean5/after/clerestory.png');self.assertEqual(sha(t),a['image']);self.assertEqual(sha('assembled_d5/industrial/model.blend'),a['blend']);self.assertEqual(sha('review/glint5.py'),a['script']);self.assertGreater(a['rays'],0);self.assertEqual(a['rays'],sum(a['hits'].values()));self.assertEqual(a['miss'],0);self.assertEqual(a['rays'],int((np.array(__import__('PIL.Image',fromlist=['open']).open(t))[:,:,:3].min(axis=2)>=250).sum()))
if __name__=='__main__':unittest.main()
