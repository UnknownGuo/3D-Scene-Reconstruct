from core import *
import json,sys,unittest,numpy as np
from pathlib import Path
X=Path(__file__).resolve().parents[1];f=X/'delivery'/sys.argv[1]/'index.html';txt=f.read_text();p=json.loads(txt.split('<script id="payload" type="application/json">')[1].split('</script>')[0]);sys.argv=sys.argv[:1]
class Evidence(unittest.TestCase):
 def test_views(self):
  self.assertFalse('[truncated]'in txt);self.assertTrue('heading' in p,'no paired geometric orientation results');self.assertEqual(set(p['heading']),set(p['lane']));self.assertTrue('id="roadAngles"' in txt);self.assertTrue('id="roadReview"' in txt);self.assertEqual(sum(1 for z in p['lane'].values()if z['width']>18),27);self.assertEqual(sum(1 for z in p['lane'].values()if z['near']<0),47)
  for s in sites:
   q=load(X/'review10/heading/cold'/(s+'.json'));self.assertEqual(q['to'],p['sites'][s]['hash']);self.assertEqual(q['from'],p['sites'][s]['old']);
   for k,v in q['rows'].items():
    if not v['same']:self.assertEqual(p['heading'][s+'/'+k],v)
  print('TRUE ANGLES',len(p['heading']))
if __name__=='__main__':unittest.main()
