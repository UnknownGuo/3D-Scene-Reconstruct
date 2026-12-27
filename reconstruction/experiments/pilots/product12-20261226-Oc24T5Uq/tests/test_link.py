from core import *
import unittest,copy,tempfile
from ground_link import current
class Replay(unittest.TestCase):
    def setUp(self):
        root=P/'buildings/final4h'
        self.s=next(s for s in sites if 'terrain_recheck' in load(root/'lod22'/s/'ready.json'))
        self.b=load(root/'base'/self.s/'ready.json')
        self.l=load(root/'lod22'/self.s/'ready.json')
        self.d=load(root/'lod22'/self.s/'decisions.json')
    def link(self):
        return current(self.s,self.d,self.l,self.b,self.b['terrain_sha'])
    def test_bound(self):
        k=self.link()
        self.assertEqual(self.d['terrain_sha'],self.l['original_terrain_sha'])
        self.assertEqual(k['terrain_sha'],self.b['terrain_sha'])
        self.assertNotEqual(k['terrain_sha'],k['source_terrain_sha'])
    def test_stale(self):
        self.d['terrain_sha']='0'*64
        with self.assertRaises(ValueError):self.link()
    def test_corrupted_witness(self):
        self.l['terrain_recheck_sha']='0'*64
        with self.assertRaises(ValueError):self.link()
    def test_missing_context(self):
        self.l.pop('original_terrain_sha')
        with self.assertRaises(ValueError):self.link()
    def test_changed_mask(self):
        with tempfile.TemporaryDirectory() as t:
            d=load(self.l['terrain_recheck']);d['eligibility'][0]['point_masks_equal']=False
            p=Path(t)/'different.json';save(p,d)
            self.l.update(terrain_recheck=str(p),terrain_recheck_sha=sha(p))
            with self.assertRaises(ValueError):self.link()
    def test_false_activation(self):
        t=self.d['decisions'][0];t['replace']=not t['replace']
        with self.assertRaises(ValueError):self.link()
    def test_moved_road(self):
        with tempfile.TemporaryDirectory() as t:
            d=load(self.l['terrain_recheck']);q=next(x for x in d['eligibility']if x['checks'])
            q['checks'][0]['road']+=1
            p=Path(t)/'different.json';save(p,d)
            self.l.update(terrain_recheck=str(p),terrain_recheck_sha=sha(p))
            with self.assertRaises(ValueError):self.link()
