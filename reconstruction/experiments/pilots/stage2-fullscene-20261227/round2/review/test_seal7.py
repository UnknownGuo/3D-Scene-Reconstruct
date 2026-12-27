from core import *
import unittest
class Match(unittest.TestCase):
 def test_linked(self):
  h=Path('book5/inspect7/index.html').read_text();u=json.loads(h.split('<script id="packet" type="application/json">')[1].split('</script>')[0])['contrast7'];self.assertIn('echo',u.keys(),'need independently observed calls');v=u['echo'];self.assertEqual(v['stations'],939);self.assertEqual(v['calls'],3756);self.assertEqual(v['echo_code'],sha('review/echo7.py'));self.assertEqual(v['base_code'],u['controller']);self.assertTrue(v['source_verification']);self.assertEqual(v['empty'],22);self.assertEqual(v['differences'],[]);self.assertEqual(set(v['sites']),set(sites));self.assertEqual(len(v['exit']),14);self.assertEqual(set(v['exit'].values()),{'0'})
  for s,a in v['sites'].items():
   self.assertEqual(sha(Path('audit/echo7',s,'trace.json')),a['trace']);self.assertEqual(a['n'],u['sites'][s]['n']);self.assertEqual(a['fresh'],4*a['n']);self.assertEqual(a['equal'],a['n']);self.assertEqual(a['native'],sha(Path('assembled_d5',s,'rt/scene.xml')));self.assertEqual(a['parent'],sha(Path('assembled_d5',s,'welded/rt/scene.xml')))
if __name__=='__main__':unittest.main()
