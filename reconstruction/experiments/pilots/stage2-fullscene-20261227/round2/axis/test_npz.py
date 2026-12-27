import unittest,importlib.util,json
from pathlib import Path
import numpy as np
post=None
if importlib.util.find_spec('verify'):
    import verify as post

class NPZTests(unittest.TestCase):
    def test_cross_sections(self):
        self.assertTrue(hasattr(post,'cross_sections'),'missing independent mesh test')
        root=Path(__file__).resolve().parent/'out'
        n=0
        for path in root.glob('*/patch.json'):
            for x in json.loads(path.read_text())['extras']:
                q=np.load(path.parent/x['mesh']);info=json.loads((path.parent/x['evidence']['detail']).read_text());meta=info['geometry']
                v=q['v'];f=q['f'];result=post.cross_sections(v.astype('f4'),f,meta);n+=1
                self.assertGreater(result['measured'],100);self.assertEqual(result['missing_rays'],0)
                self.assertEqual(result['axis_errors'],0);self.assertEqual(result['changes'],0)
                self.assertLess(result['section_error_m'],.0001);self.assertLess(result['center_error_m'],.0001)
                self.assertGreaterEqual(result['clamp_stations'],3)
        self.assertGreaterEqual(n,2)
        self.assertGreater(post.cross_sections(v+[0,0,.05],f,meta)['axis_errors'],0)
        self.assertGreater(post.cross_sections(v,f[::2],meta)['missing_rays'],0)
        v0=v.copy();v0[:,2]*=1.03
        self.assertGreater(post.cross_sections(v0,f,meta)['changes'],0)

    def test_receipt(self):
        self.assertTrue(hasattr(post,'receipt'),'missing post-export evidence')
        root=Path(__file__).resolve().parent/'out'
        j=post.receipt(root)
        self.assertEqual(j['sites'],len(list(root.glob('*/patch.json'))))
        self.assertEqual(j['total'],json.loads((root/'summary.json').read_text())['total'])
        self.assertEqual(j['axis_errors']+j['changes']+j['missing_rays'],0)
        for row in j['objects']:
            self.assertTrue(row['pass']);self.assertEqual(row['fp32']['measured'],row['fp64']['measured'])
            self.assertGreater(row['matched_two_views'],.9*row['stations']);self.assertGreaterEqual(len(row['camera_names']),3)
            self.assertGreaterEqual(row['fitted_points'],1000);self.assertGreater(row['foot_count'],0)
            self.assertLess(row['max_sole_gap_m'],.001);self.assertGreater(row['min_sole_gap_m'],0.)

    def test_verify_command(self):
        import subprocess,sys,tempfile
        base=Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(dir=base/'tmp') as d:
            path=Path(d)/'check.json'
            cmd=[sys.executable,'-B',str(base/'verify.py'),'out',str(path)]
            r=subprocess.run(cmd,cwd=base,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertTrue(path.is_file(),'missing audit file')
            data=json.loads(path.read_text());self.assertTrue(data['pass'])
            self.assertGreater(data['measured'],500)
            self.assertNotEqual(subprocess.run(cmd,cwd=base,capture_output=True).returncode,0)
            self.assertNotEqual(subprocess.run(cmd[:-1]+[str(base.parent/'invalid.json')],cwd=base,capture_output=True).returncode,0)
