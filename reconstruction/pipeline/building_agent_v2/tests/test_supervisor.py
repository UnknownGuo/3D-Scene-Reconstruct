"""Local-only synthetic state transitions. Never opens a worker or runs a real model."""
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import sys,json,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import supervise as s
class Tests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.d=Path(tmp.name)
        for f,v in [('job',dict(outputLimit=110000)),('request',dict(model='test/fake',thinking='max')),
                    ('signature',s.bridge.signature()),('state',dict(state='budget',tokensOut=110400,calls=23))]:
            s.write(self.d/(f+'.json'),v)
        for n in ['actions','events']:(self.d/(n+'.jsonl')).write_text('')
    def trial(self,selected):
        d=self.d;self.work=[]
        def command(argv,**kw):
            self.work.append(argv[0])
            if argv[0]=='./extend':
                (d/'cycle-one').mkdir()
                s.write(d/'job.json',dict(outputLimit=180000))
                s.write(d/'state.json',dict(state='budget',tokensOut=181000,calls=30))
            else:
                assert argv[0]=='node'
                s.write(d/'closing'/'choice.json',dict(usage=dict(output=516),rev=selected,ok=True,note='选择先前的版本作为本次开发候选，保留原件。',stop='toolUse'))
        def bridge(path,q):
            self.assertEqual(q['action'],'finish')
            self.assertEqual(q['rev'],selected)
            s.write(d/'delivery.json',q);return dict(ok=True,rev=q['rev'])
        with patch.object(s.subprocess,'run',command),patch.object(s.time,'sleep'),patch.object(s,'verify') as check,patch.object(s.bridge,'main',bridge),patch.object(s,'packet',return_value=dict(candidates=[dict(rev='r003'),dict(rev='r005')])):
            s.supervise(d)
            self.assertEqual(check.called,selected in ('r003','r005') and not (d/'pause').exists())
    def test_old(self):
        self.trial('r003')
        self.assertEqual(self.work,['./extend','node'])
        state=s.read(self.d/'state.json')
        self.assertEqual((state['state'],state['tokensOut'],state['rev'],state['calls']),('done',181516,'r003',31))
        self.assertEqual(s.read(self.d/'closing/before-state.json')['state'],'budget')
    def test_bad(self):
        with self.assertRaisesRegex(ValueError,'unknown choice'):self.trial('r006')
        self.assertEqual(s.read(self.d/'state.json')['state'],'stopped')
        self.assertFalse((self.d/'delivery.json').exists())
    def test_base(self):
        self.trial('base');self.assertEqual(s.read(self.d/'state.json')['last'],'keep-base')
        self.assertFalse((self.d/'delivery.json').exists())
    def test_pause(self):
        (self.d/'pause').touch();self.trial('r005')
        self.assertEqual(self.work,[])
    def test_history(self):
        h=[dict(action='script',ok=True,rev='r001'),dict(action='compare',rev='r001',mode='textured',images=['a','b'],ok=False),
           dict(action='patch',rev='r002',ok=True),dict(action='compare',rev='r002',mode='textured',images=['a','b'],ok=True)]
        self.assertEqual([r['rev'] for r in s.eligible(h)],['r002'])
if __name__=='__main__':unittest.main()
