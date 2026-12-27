from core import *
from pathlib import Path
import numpy as np,unittest,cv2
X=Path(__file__).resolve().parents[1];P=X/'private';B=X/'native11'
class Fresh(unittest.TestCase):
 def test_real(self):
  seen=set();total=0;tags={};mx=0
  for folder in ['wall12_original','registered12']:
   d=P/folder;self.assertTrue((d/'registry.json').is_file(),'missing native11 rerender');r=load(d/'registry.json')
   for a in r:
    k=a['key'];s=a['site'];self.assertNotIn(k,seen);seen.add(k);fn=d/'model'/(k+'.png');self.assertTrue(fn.is_file(),'no actual image');ref=load(fn.with_suffix('.json'));self.assertEqual(ref['pose_hash'],a['pose_hash']);self.assertEqual(ref['sha256'],sha(fn));self.assertEqual(ref['model_sha'],sha(B/s/'model.blend'));self.assertEqual(ref['registry_sha'],sha(d/'registry.json'));self.assertEqual(ref['script'],sha(X/'checks/readcam.py'));self.assertEqual(a['photo_sha'],sha(d/'photo'/fn.name));self.assertLess(ref['max_KRT_px'],.05);old=X/'delivery/view10c/views/after'/fn.name;diff=np.abs(cv2.imread(str(old)).astype('i2')-cv2.imread(str(fn)));tags[k]=dict(channels=int((diff>0).sum()),max=int(diff.max()),pixels=int((diff>0).any(2).sum()),old=sha(old),new=sha(fn),model=ref['model_sha'],pose=a['pose_hash']);total+=int((diff>0).sum());mx=max(mx,int(diff.max()))
  self.assertEqual(len(seen),47);self.assertEqual(seen,{z['key']for d in ['joint_view','detail8']for z in load(P/d/'registry.json')});print('47 ACTUAL',total,mx,sum(v['pixels']for v in tags.values()),sum(v['new']==v['old']for v in tags.values()));report=X/'review11/imagecheck12.json'
  if report.exists():self.assertEqual(load(report),tags)
  else:save(report,tags)
if __name__=='__main__':unittest.main()
