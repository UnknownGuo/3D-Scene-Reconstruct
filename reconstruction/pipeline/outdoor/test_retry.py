from agent_loop import *
import unittest,tempfile
from unittest.mock import Mock,patch
class Tests(unittest.TestCase):
    def test_hard_veto(self):
        for action in ['revert','keep']:
            bot=Mock();bot.ask.return_value=dict(tool=action)
            t=RetryTool(Mock(),bot,Mock(),None);t.proposal='plane'
            self.assertEqual(t.ask('review_roof',[],None,['keep','revert']),dict(tool=action))
            self.assertEqual(bot.ask.call_count,1)
    def test_no_recheck_if_no_evidence(self):
        bot=Mock();bot.ask.return_value=dict(tool='retry')
        with tempfile.TemporaryDirectory() as td,patch('agent_loop.Body.read') as b,patch('agent_loop.expansion') as v:
            b.return_value=type('Proof',(),dict(name='plane'))
            folder=Path(td);save(folder/'ranking.json',dict(survived=['plane']))
            v.return_value=dict(passed=False)
            t=RetryTool(Mock(),bot,Mock(),folder);t.proposal='plane'
            self.assertEqual(t.ask('review_roof',[],None,[])['tool'],'retry')
            self.assertEqual(bot.ask.call_count,1)
    def test_single_recheck_only(self):
        bot=Mock();bot.ask.return_value=dict(tool='retry')
        with tempfile.TemporaryDirectory() as td,patch('agent_loop.Body.read') as b,patch('agent_loop.expansion') as v,patch('agent_loop.diagnostic') as d:
            b.return_value=type('Proof',(),dict(name='gable'))
            folder=Path(td);save(folder/'ranking.json',dict(survived=['gable']))
            v.return_value=dict(passed=True,before=dict(loss=2.),after=dict(loss=.6))
            d.return_value=np.zeros((20,20,3),'u1'),['a','b','c']
            t=RetryTool(Mock(),bot,Mock(),folder);t.proposal='gable'
            self.assertEqual(t.ask('review_roof',[],None,[])['tool'],'retry')
            self.assertEqual(bot.ask.call_count,2)
            self.assertEqual(t.ask('review_roof',[],None,[])['tool'],'retry')
            self.assertEqual(bot.ask.call_count,3)
            self.assertEqual(d.call_count,1)
    def test_views(self):
        x=Mock()
        row=dict(loss=.3,views=1,pixels=100,hit=.95,overlap=.89)
        x.compare.side_effect=[row,dict(row,loss=.1)]
        s=type('Fit',(),dict(name='plane'))()
        self.assertFalse(expansion(x,s)['passed'])
        x.compare.side_effect=[dict(row,views=3),dict(row,views=3,pixels=20)]
        with self.assertRaises(ValueError):expansion(x,s)
if __name__=='__main__':unittest.main()
