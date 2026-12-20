"""Offline control-flow replay of the real length checkpoint, without API credentials."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os,unittest,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import unattended as u
class Recovery(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.d=Path(tmp.name)/'test_job';d=self.d
        (d/'closing').mkdir(parents=True)
        u.write(d/'unattended.json',u.entry_files())
        original=Path(os.environ.get('BA_TEST_CHECKPOINT', u.root/'tests/fixtures_retry'))
        for src,dest in [('selection-retry/before-state.json','state.json'),('closing/choice.json','closing/choice.json'),
                         ('selection-retry/before-request.json','request.json'),('closing/model.json','closing/model.json')]:
            u.write(d/dest,u.read(original/src))
    def test_recover_on_real_checkpoint_only_once(self):
        self.assertTrue(u.should_retry(self.d))
        with patch.object(u,'supervise',side_effect=ValueError('no valid selection')),patch.object(u.subprocess,'run') as child:
            u.run(self.d)
            child.assert_called_once_with(['./retry-selection','--run','test_job'],check=True)
            (self.d/'selection-retry').mkdir()
            with self.assertRaises(ValueError):u.run(self.d)
            self.assertEqual(child.call_count,1)
    def test_other_errors(self):
        for error in ('assembly failed','wrong selection','source changed'):
            with patch.object(u,'supervise',side_effect=ValueError(error)),patch.object(u.subprocess,'run') as child:
                with self.assertRaises(ValueError):u.run(self.d)
                child.assert_not_called()
    def test_do_not_reopen(self):
        for name in ['pause','delivery.json','selection-retry']:
            p=self.d/name;p.touch()
            self.assertFalse(u.should_retry(self.d));p.unlink()
        u.write(self.d/'request.json',{'model':'other'})
        self.assertFalse(u.should_retry(self.d))
    def test_length_only(self):
        for reason in ('stop','toolUse','aborted','error'):
            u.write(self.d/'closing/choice.json',dict(stop=reason,rev=None,ok=False))
            self.assertFalse(u.should_retry(self.d))
    def test_completed(self):
        with patch.object(u,'supervise',return_value=None),patch.object(u.subprocess,'run') as child:
            u.run(self.d);child.assert_not_called()
    def test_new_job(self):
        (self.d/'unattended.json').unlink()
        with patch.object(u.subprocess,'check_output',return_value='test_job\n') as launch,patch.object(u,'directory',return_value=self.d),patch.object(u.subprocess,'run') as child:
            u.main(['example/first:B001'])
            launch.assert_called_once_with(['./agent','start','example/first:B001'],text=True)
            self.assertIn('./unattended --worker test_job',child.call_args.args[0][-1])
            self.assertEqual(u.read(self.d/'unattended.json'),u.entry_files())
if __name__=='__main__':unittest.main()
