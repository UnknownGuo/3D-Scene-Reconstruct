from competition import *
import unittest
def option(score,hit=.94,overlap=.83,valid=True,fit0=.12,fit1=.33,depth=None):
    return dict(valid=valid,score=score,metrics=dict(loss=score,mean_depth=score if depth is None else depth,hit=hit,overlap=overlap),fit=dict(p50=fit0,p90=fit1))
def winners(**kw):return shortlist(kw)[0]
class ReviewTests(unittest.TestCase):
    def test_domination_not_a_fixed_shape(self):
        for key in ['plane','hip','gable']:
            names={k:option(.33) for k in ['plane','hip','gable']};names[key]=option(.21)
            self.assertEqual(winners(**names),[key])
    def test_small_difference_for_review(self):
        self.assertEqual(winners(gable=option(.22),hip=option(.205)),['hip','gable'])
    def test_complex(self):
        self.assertEqual(winners(facets=option(.15),gable=option(.38,fit1=.87)),['facets'])
        self.assertEqual(winners(facets=option(.18),plane=option(.21)),['plane'])
    def test_strong_hit_protected(self):
        self.assertEqual(winners(hip=option(.20,hit=.81),gable=option(.30,hit=.97)),['hip','gable'])
        self.assertEqual(winners(plane=option(.15,overlap=.55),hip=option(.28)),['plane','hip'])
    def test_guard_supersedes_score(self):
        self.assertEqual(winners(gable=option(.1,valid=False),plane=option(.3)),['plane'])
        self.assertEqual(winners(plane=option(.01,valid=False)),[])
        self.assertEqual(winners(),[])
    def test_final_gate(self):
        f=option(.80)['metrics']
        self.assertFalse(approved_score(f,option(.79)['metrics'],0))
        self.assertFalse(approved_score(f,option(.75)['metrics'],.032))
        self.assertFalse(approved_score(f,option(.24,hit=.87)['metrics'],0))
        self.assertFalse(approved_score(f,option(.25,overlap=.5)['metrics'],0))
        self.assertTrue(approved_score(f,option(.29)['metrics'],.032))
    def test_crease_filter(self):
        from trimesh.creation import box
        x=box([8.,7.,6.])
        self.assertEqual(len(seams(Body(x.vertices,x.faces,'plane',{}))),0)
    def test_initial_controller_unchanged(self):
        prev=base.session.__globals__['edit_roof']
        q=clone(base,edit_roof=shape_review)
        self.assertIs(base.session.__globals__['edit_roof'],prev)
        self.assertIs(q.session.__globals__['edit_roof'],shape_review)
if __name__=='__main__':unittest.main()
