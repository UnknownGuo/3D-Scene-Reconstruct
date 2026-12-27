from pathlib import Path
import importlib.util, json, unittest
import numpy as np
import axis
import observations as ob

qc=None
if importlib.util.find_spec('cloud_vote'):import cloud_vote as qc

class VoteTests(unittest.TestCase):
    def test_pooled(self):
        self.assertTrue(hasattr(qc,'pooled'),'missing all-leg cloud verification')
        path=axis.HERE/'out';result=qc.pooled(path)
        self.assertTrue(result['pass'])
        self.assertEqual(result['sites'],len(ob.sites))
        self.assertEqual(len(result['objects']),ob.load(path/'summary.json')['total'])
        for r in result['objects']:
            self.assertLess(abs(r['pooled_width_m']-r['width_m']),.06)
            self.assertLess(abs(r['pooled_center_m']),.07)
            self.assertGreater(r['paired_stations'],15)
            self.assertGreaterEqual(len(r['segments']),1)
            for s in r['segments']:
                self.assertGreaterEqual(min(s['left'],s['right']),10)
                self.assertLess(abs(s['median_top_delta_m']),.10)
                self.assertGreaterEqual(s['paired_stations'],2)
                self.assertLess(abs(s['median_width_m']-r['width_m']),.08)
                self.assertGreater(s['top'],100)
            self.assertTrue(all(len(t['points_sha256'])==64 for t in r['segments']))
        s=r['site'];loc=path/s;geom=ob.load(loc/(r['id']+'.json'))['geometry']
        geom['centers']=(np.asarray(geom['centers'])+[0.,0.,1.5]).tolist()
        self.assertFalse(qc.vote(s,[(r['id'],geom)])[0]['pass'])

    def test_cli(self):
        import subprocess,sys,tempfile
        with tempfile.TemporaryDirectory(dir=axis.HERE/'tmp') as d:
            dest=Path(d)/'evidence.json';args=[sys.executable,'-B',str(axis.HERE/'cloud_vote.py'),'out',str(dest)]
            r=subprocess.run(args,capture_output=True,cwd=axis.HERE)
            self.assertEqual(r.returncode,0,r.stderr);self.assertTrue(dest.exists(),'missing saved cloud vote')
            j=json.loads(dest.read_text());self.assertTrue(j['pass']);self.assertEqual(j['sites'],len(ob.sites))
            self.assertNotEqual(subprocess.run(args,capture_output=True,cwd=axis.HERE).returncode,0)
