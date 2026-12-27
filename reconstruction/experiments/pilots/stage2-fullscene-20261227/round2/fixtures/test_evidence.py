import unittest,tempfile,importlib.util,json
from pathlib import Path
import numpy as np
from PIL import Image

class Evidence(unittest.TestCase):
    def test_pair_from_signed_frames(self):
        self.assertIsNotNone(importlib.util.find_spec('evidence_fx'),'missing camera evidence')
        import evidence_fx as e
        with tempfile.TemporaryDirectory(dir='.') as loc:
            source=Path('pilot2b')
            patch=next(q for q in sorted(source.glob('*/patch.json')) if len(json.loads(q.read_text())['extras']))
            data=json.loads(patch.read_text());p=data['extras'][0]
            rec=e.render(data['site'],p,Path(loc))
            self.assertEqual(len({v['name'] for v in rec['views']}),2)
            self.assertEqual({v['role'] for v in rec['views']},{'modeling'})
            for i in rec['views']:
                self.assertIn(i['name'],p['cameras']);self.assertTrue(i['photo_sha'])
                a,b=np.asarray(Image.open(Path(loc)/i['original'])),np.asarray(Image.open(Path(loc)/i['overlay']))
                self.assertEqual(a.shape,b.shape)
                self.assertTrue((a!=b).any())
                self.assertEqual(a.shape[1],i['crop'][2]-i['crop'][0])
