from core import *
import unittest,hashlib
class Bound(unittest.TestCase):
    def test_archived_source(self):
        p=Path('book5/inspect7/index.html');z=json.loads(p.read_text().split('<script id="packet" type="application/json">')[1].split('</script>')[0]);self.assertIn('chain7',z['contrast7'].keys(),'need both scenes, image and registry identities');b=z['contrast7']['chain7'];self.assertEqual(b['script'],sha('review/bind7.py'));self.assertEqual(len(b['views']),25);self.assertEqual(set(b['proof']),set(sites));self.assertEqual(len(b['overlays']),4)
        for card in z['cards']:
            obj=b['views'][card['id']];site=card['site'];self.assertEqual(card['pose_hash'],obj['pose']);self.assertEqual(obj['photo'],card['sha']['photo']);self.assertEqual(obj['registry'],sha(Path('private',card['src'],'registry.json')));self.assertEqual(obj['old'],sha(Path('../integrated',site,'model.blend')));self.assertEqual(obj['d5'],sha(Path('assembled_d5',site,'model.blend')));self.assertEqual(obj['old_rt'],sha(Path('../integrated',site,'rt/manifest.json')));self.assertEqual(obj['rt'],sha(Path('assembled_d5',site,'rt/manifest.json')));self.assertEqual(obj['views'],[sha(Path('private',card['src'],k,card['id']+'.json'))for k in ['before','after']]);self.assertTrue(obj['same']);
        for k,v in b['proof'].items():
            t=Path('assembled_d5',k);self.assertEqual(v['cold'],sha(t/'cold.json'));self.assertEqual(v['rt'],sha(t/'rt_check.json'));self.assertEqual(v['seal'],sha(t/'proof.json'));self.assertEqual(v['binding'],sha(Path('cert5',k+'.json')));self.assertTrue(v['edited']and v['one_terrain']and v['same_indices']and v['same_positions']);self.assertTrue(v['pending'])
if __name__=='__main__':unittest.main()
