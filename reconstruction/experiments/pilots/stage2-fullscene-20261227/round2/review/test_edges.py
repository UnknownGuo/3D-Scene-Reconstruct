from core import *
import sys,unittest
class Probe(unittest.TestCase):
 def test_all(self):
  for s in os.getenv('TEST_SITES',' '.join(sites)).split():
   p=Path('assembled_g1')/s;manifest=load(p/'rt/manifest.json');pre=p/'eaves/plan.json';self.assertTrue(pre.exists(),'no complete seam register '+s);d=load(pre);self.assertEqual(d['radio'],sha(p/'rt/manifest.json'));self.assertEqual(d['welded'],sha(p/'welded/rt/manifest.json'));self.assertEqual(set(d['ids']),set(manifest['split_entities']));q=[z for z in d['edges']if 'probe'in z];self.assertEqual(len(set(i['name'] for i in q)),len(q));self.assertTrue(all(z.get('reason')or 'probe'in z for z in d['edges']))
   for row in q:
    f=pre.parent/(row['name']+'.json');self.assertTrue(f.is_file(),str(f));v=load(f);self.assertEqual(v['plan'],sha(pre));self.assertEqual(v['name'],row['name']);self.assertEqual(set(v['trials']),{'welded','off','on'});self.assertTrue(v['probe']==row['probe']);self.assertEqual(v['drop'],v['trials']['welded']['pass_physics'] and not v['trials']['on']['pass_physics'])
if __name__=='__main__':unittest.main()
