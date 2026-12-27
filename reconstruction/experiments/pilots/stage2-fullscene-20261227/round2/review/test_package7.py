from core import *
import unittest,json,re
class Delivery(unittest.TestCase):
 def test_document(self):
    txt=Path('book5/inspect7/index.html').read_text();head,pkt=txt.split('<script id="packet" type="application/json">');q=json.loads(pkt.split('</script>',1)[0]);x=q['contrast7'];self.assertFalse('file:' in txt,'broad filesystem scheme');self.assertIn("connect-src 'none'",head);self.assertIn("img-src 'self' data:",head);self.assertIn('两个种子均丢',head);self.assertIn('复算与原记录逐站一致',head);self.assertIn('单条路径增益',head);self.assertIn('不计入上方 68 次',head);self.assertIn('test_zero7',head);self.assertIn('test_portable5b',head);self.assertEqual(len(x['matrix']),6);self.assertEqual({t['test']:t['failures']for t in x['matrix']},{'test_cert5':7,'test_control7':2,'test_portable5b':3,'test_zero7':6,'test_visibility_ids7':1,'test_drape6':2});self.assertIn('复算SHA256',txt);self.assertEqual(sum(1 for t in x['readout']['per_station'] if t['sha']==t['echo']['file']),939);self.assertEqual(sum(sum(v['echo']['empty'])for v in x['readout']['per_station']),22);self.assertEqual(len(set(c['id'] for c in q['cards'])),25);self.assertFalse(q['accept']or q['transfer'])
if __name__=='__main__':unittest.main()
