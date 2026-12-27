import unittest,tempfile,importlib.util,json
from pathlib import Path
class Replay(unittest.TestCase):
    def test_cache_replay_and_scope(self):
        self.assertIsNotNone(importlib.util.find_spec('replay_fx'),'missing locked replay')
        from replay_fx import check_sources, scope
        with self.assertRaises(ValueError):scope('../private')
        with self.assertRaises(ValueError):scope('pred')
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            root=Path(tmp)
            result=check_sources(root,[])
            self.assertTrue(len(result['models'])>=9)
            self.assertTrue(all(len(s)==64 for s in result['models'].values()))
            self.assertFalse(result['ledgers'])

    def test_runner_protects_existing_folders(self):
        import subprocess
        script=Path('pipeline.sh')
        self.assertTrue(script.is_file(),'no pinned environment')
        p=subprocess.run(['bash',str(script),'check','pred'],capture_output=True,text=True)
        self.assertNotEqual(p.returncode,0)
        p=subprocess.run(['bash',str(script),'check','../other'],capture_output=True,text=True)
        self.assertNotEqual(p.returncode,0)
        p=subprocess.run(['bash',str(script),'check','expected_replay_test'],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('GPU disabled',p.stdout)
