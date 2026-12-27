from core import *
import unittest
class Dossier(unittest.TestCase):
 def test_scope(self):
  f=Path('book5/data.json');self.assertTrue(f.is_file(),'missing dossier');r=load(f);self.assertEqual([s['id']for s in r['scenes']],list(sites));self.assertEqual(len(r['cards']),len(load('private/clean5/registry.json'))+len(load('private/clean_attach5/registry.json')));self.assertEqual(len(set(z['id']for z in r['cards'])),len(r['cards']));self.assertEqual(sum(a['buildings'] for a in r['scenes']),258);self.assertEqual(sum(a['faces'][2]for a in r['scenes']),r['terrain']['faces']['round2']);self.assertFalse(r['accept']);self.assertFalse(r['transfer']);self.assertEqual(len(r['fail']),sum(bool(v['rc']) for v in load('checks/strict5/index.json')));self.assertNotIn('/home/',f.read_text());self.assertNotIn('/Users/',f.read_text());self.assertEqual(r['builder'],sha('review/data5.py'))
  for a in r['scenes']:
   s=a['id'];self.assertTrue(a['holds']);self.assertEqual(a['hash'],sha(Path('assembled_d5',s,'model.blend')));self.assertEqual(a['buildings'],len(a['ledger']));self.assertEqual(a['edge']['eligible'],len(a['rows']));self.assertEqual(a['pairings'],len(load(Path('assembled_d5',s,'rf.json'))['additional']));self.assertEqual(a['trees']['total'],a['trees']['replaced']+a['trees']['fallbacks']);self.assertFalse(a['changed']);self.assertTrue(a['mask_tests'])
if __name__=='__main__':unittest.main()
