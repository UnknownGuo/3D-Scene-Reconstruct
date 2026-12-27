from pathlib import Path
import os,json,unittest
from PIL import Image
class Triptych(unittest.TestCase):
 def test_camera_lock(self):
  d=Path(os.environ['CARDS']);self.assertTrue((d/'registry.json').is_file(),'no frozen perspective crops');pts=json.loads((d/'registry.json').read_text());self.assertTrue(pts)
  for x in pts:
   k=x['key'];self.assertEqual(x['role'],'modeling');self.assertGreater(x['raw_width'],x['source_shape'][1]);self.assertGreater(x['photo_ncc'],.75);self.assertEqual(len(x['raw_sha256']),64);self.assertGreaterEqual(x['native_width'],80)
   for layer in ('photo','before','after'):
    f=d/layer/(k+'.png');self.assertTrue(f.exists(),str(f));im=Image.open(f);self.assertEqual(list(im.size),x['size']);self.assertGreaterEqual(im.width,1200);self.assertGreater(max(b-a for a,b in im.convert('RGB').getextrema()),18)
    if layer!='photo':
     m=json.loads(f.with_suffix('.json').read_text());self.assertEqual(m['pose_hash'],x['pose_hash']);self.assertLess(m['max_KRT_px'],.05);self.assertEqual(m['engine'],'CYCLES');self.assertEqual(m['site'],x['site'])
if __name__=='__main__':unittest.main()
