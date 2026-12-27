from core import *
from pathlib import Path
import numpy as np,sys,unittest,cv2
X=Path(__file__).resolve().parents[1];P=X/'private';A=P/'joint_view';T=X/'landexp/fillet12b'
class View(unittest.TestCase):
 def test_views(self):
  n=0
  for key in ['car','natural','shore','riser','shoal']:
   with self.subTest(key=key):
    base=A/'model'/(key+'.json');rb=load(base);views={}
    for mode in ('original','shape','coat','both'):
     d=P/('wall12_'+mode);j=d/'model'/(key+'.json');self.assertTrue(j.exists(),'missing registered view');a=load(j);self.assertEqual(a['pose_hash'],rb['pose_hash']);self.assertEqual(a['sha256'],sha(j.with_suffix('.png')));self.assertLess(a['max_KRT_px'],.05);q=np.load(d/'line'/(key+'_after.npz'));self.assertEqual(str(q['model']),a['model_sha']);views[mode]=q['hit'];n+=1
     if mode=='original':
      self.assertEqual(a['sha256'],rb['sha256']);self.assertTrue(np.array_equal(views[mode],np.load(A/'line'/(key+'_after.npz'))['hit']));continue
     z=load(d/'line'/(key+'_direct.json'));self.assertEqual(z['calc'],sha(X/'checks/compare12.py'));self.assertEqual(z['new'],a['model_sha']);self.assertEqual(z['old'],load(P/'wall12_original/model'/(key+'.json'))['model_sha']);self.assertEqual(z['old_map'],sha(P/'wall12_original/line'/(key+'_after.npz')));self.assertEqual(z['new_map'],sha(d/'line'/(key+'_after.npz')));self.assertEqual(z['pose'],rb['pose_hash']);self.assertEqual(z['self_q90_before'],load(A/'line'/(key+'.json'))['self_q90_after'])
    self.assertTrue(np.array_equal(views['shape'],views['both']));self.assertTrue(np.array_equal(views['coat'],views['original']))
  print('REGISTERED',n);self.assertEqual(n,20)
if __name__=='__main__':unittest.main()
