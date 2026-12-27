from pathlib import Path
import unittest,importlib.util,tempfile,sys,os,json
import axis
import observations as ob
rel=None
if importlib.util.find_spec('release'):
    import release as rel

class Release(unittest.TestCase):
    def test_release(self):
        self.assertTrue(hasattr(rel,'release'),'missing frozen rerun entry')
        scene=next(s for s in ob.sites if ob.sites[s]['adapter']=='public_project' and len(ob.geometry(s))<100)
        with tempfile.TemporaryDirectory(dir=axis.HERE/'tmp') as w:
            out=Path(w)/'new'
            info=rel.release(out,[scene]);self.assertEqual(info['total'],0)
            self.assertTrue((out/'summary.json').exists());self.assertEqual(info['sites'][0]['site'],scene)
            self.assertEqual(info['sites'][0]['patch_sha256'],ob.sha(out/scene/'patch.json'))
            with self.assertRaises((ValueError,FileExistsError)):rel.release(out,[scene])
            with self.assertRaises(ValueError):rel.release(axis.HERE.parent/'bad',[scene])

    def test_wrapper(self):
        import subprocess
        path=axis.HERE/'run.sh';self.assertTrue(path.is_file(),'missing tmux entry')
        for tag in ('../bad','out',''):
            result=subprocess.run(['bash',str(path),tag],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('fresh',result.stderr)
