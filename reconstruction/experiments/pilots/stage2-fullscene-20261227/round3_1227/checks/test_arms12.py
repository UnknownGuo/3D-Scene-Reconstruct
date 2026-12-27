from core import *
import unittest,numpy as np,cv2
from pathlib import Path
X=Path(__file__).resolve().parents[1];P=X/'private';R=X/'review11';B=X/'native11'
class Cohort(unittest.TestCase):
 def test_ablation(self):
  n=0;changes={};exact=[]
  for a in load(P/'wall12_original/registry.json'):
   k=a['key'];s=a['site'];ds={};z={};photos={}
   for md in ('original','shape','coat','both'):
    d=P/('wall12_'+md);p=d/'model'/(k+'.png');r=load(p.with_suffix('.json'));nm=B/s/'model.blend' if md=='original'else X/'landexp/fillet12b'/s/md/'model.blend';self.assertEqual(r['model_sha'],sha(nm));self.assertEqual(r['pose_hash'],a['pose_hash']);self.assertEqual(r['script'],sha(X/'checks/readcam.py'));self.assertEqual(r['sha256'],sha(p));self.assertEqual(r['registry_sha'],sha(d/'registry.json'));self.assertLess(r['max_KRT_px'],.05);photos[md]=cv2.imread(str(p));p0=d/'line'/(k+'_after.npz');v=np.load(p0);ds[md]=v['hit'];self.assertEqual(str(v['model']),sha(nm));self.assertEqual(str(v['pose']),a['pose_hash']);n+=1
    if md=='original':
     self.assertTrue(np.array_equal(ds[md],np.load(P/'joint_view/line'/(k+'_after.npz'))['hit']));exact.append(r['sha256']==sha(P/'joint_view/model'/p.name));continue
    t=load(d/'line'/(k+'_direct.json'));self.assertEqual(t['calc'],sha(X/'checks/compare12.py'));self.assertEqual(t['pose'],a['pose_hash']);self.assertEqual(t['old'],sha(B/s/'model.blend'));self.assertEqual(t['new'],r['model_sha']);self.assertEqual(t['new_map'],sha(p0));self.assertEqual(t['old_map'],sha(P/'wall12_original/line'/p0.name));self.assertEqual(t['self_q90_before'],load(P/'joint_view/line'/(k+'.json'))['self_q90_after']);z[md]=[t['q90_peak_before'],t['q90_peak_after'],t['self_q90_before'],t['self_q90_after']]
   self.assertTrue(np.array_equal(ds['original'],ds['coat']));self.assertTrue(np.array_equal(ds['shape'],ds['both']));changes[k]=dict(face_changes=int((ds['shape']!=ds['original']).sum()),control_changes=int((ds['coat']!=ds['original']).sum()),p90=z)
  self.assertEqual(n,20);self.assertEqual(len(changes),5);print('SPLIT PROOF',n,changes,'old png exact',exact);self.assertTrue(all(changes[k]['face_changes']>0 for k in ['car','shore','riser']));
 def test_locations(self):
  rows=load(X/'assess8/locator.json');count=0
  for s in sites:
   p=R/'locator12'/(s+'_R3.json');self.assertTrue(p.exists(),'missing native11 locator');a=load(p);self.assertEqual(a['sha'],sha(B/s/'model.blend'));self.assertEqual(a['code'],sha(X/'checks/loc12.py'))
   for k,u in a['rows'].items():
    self.assertEqual(u,rows[k]['R3']);self.assertLess(u['reprojection'],.05);count+=1
  self.assertEqual(count,47);print('LOCATOR REPEAT',count)
if __name__=='__main__':unittest.main()
