from core import *
from pathlib import Path
from collections import Counter
import sys,unittest
X=Path(__file__).resolve().parents[1];D=X/'assess8'/sys.argv[1]
class Clash(unittest.TestCase):
 def test_consistency(self):
  cnt=Counter();bad=[];blocked=[];self.assertTrue((D/'dual.json').exists(),'no joined post-AG display / radio test');q=load(D/'dual.json')
  for s in sites:
   d=X/'matched9'/s;st=load(d/'delta.json');changed={z['id']:z for z in st['lamp']['records'] if z['changed']};rows=q[s]['rows'];self.assertEqual(set(rows),set(changed));self.assertEqual(q[s]['display'],sha(d/'model.blend'));self.assertEqual(q[s]['rt'],sha(d/'rt/manifest.json'))
   for name,row in rows.items():
    self.assertTrue(row['cgal_display'] and row['cgal_rt']);self.assertEqual(len(row['clear']),5);cnt.update(lamps=1,rtclear=sum(row['clear']),hit=len(row['overlap']),new=sum(k not in row['prior']for k in row['overlap']))
    if row['overlap']:bad.append((s,name,row['overlap'],row['prior']))
    if not row['clear'][0] or sum(row['clear'])<4:blocked.append((s,name,row['blocked']))
  self.assertEqual(cnt['lamps'],106);print('CROSS',cnt,'conflicts',len(bad),bad[:5],'blocked',len(blocked),blocked[:4]);self.assertEqual(bad,[]);self.assertEqual(blocked,[])
if __name__=='__main__':unittest.main(argv=['cross'])