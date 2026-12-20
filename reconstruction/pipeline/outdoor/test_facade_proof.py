"""Coverage by source and by geometry must remain independent of filled colours."""
import unittest
import numpy as np
import trimesh
import facade_proof as proof


class WallCheck(unittest.TestCase):
    def test_no_backside(self):
        cam = (np.eye(3),np.zeros(3),np.zeros(3),np.array([[20.,0.,8.],[0.,20.,8.],[0.,0.,1.]]),16,16)
        d = np.full((16,16),3.)
        pts = np.array([[0.,0.,3.],[0.,0.,3.],[12.,0.,3.],[0.,0.,-2.]])
        n = np.array([[0.,0.,-1.],[0.,0.,1.],[0.,0.,-1.],[0.,0.,1.]])
        np.testing.assert_equal(proof.support(pts,n,cam,d,d), [True,False,False,False])
        for zbuf,D in [(d*.05,d),(d,d*2),(d,d*0)]:
            self.assertFalse(proof.support(pts,n,cam,zbuf,D).any())

    def test_independent_directions(self):
        xyz = np.zeros((3,3))
        centers = np.array([[3.,0.,0.],[4.,.05,0.],[0.,3.,0.]])
        ok = np.array([[True,True,False],[True,False,True],[False,False,True]])
        np.testing.assert_equal(proof.separated(xyz,centers,ok),[False,True,False])

    def test_disconnected_panels(self):
        left = trimesh.creation.box([2,3,4])
        right = left.copy().apply_translation([5.,0.,0.])
        both = trimesh.util.concatenate([left,right])
        ids, sides = proof.components(both)
        self.assertEqual(len(sides),8)
        self.assertTrue(all(len(x)==2 for x in sides))
        self.assertEqual(int((ids<0).sum()),8)
        p,face,wt = proof.samples(both.triangles,both.area_faces,np.flatnonzero(ids>=0))
        self.assertAlmostEqual(wt.sum(),80.)
        self.assertAlmostEqual(wt[ids[face]==0].sum(),12.)
        self.assertTrue(np.isfinite(p).all())

    def test_colours_cannot_change_measurement(self):
        idx = np.array([[-1,1],[2,0]])
        methods = np.array([[0,1],[2,0]])
        src = np.array([[-1,0],[-1,-1]])
        views = [dict(chosen=1)]
        for rgb in [np.zeros((2,2,3),'u1'), np.full((2,2,3),173,'u1')]:
            rgb[methods==0]=236
            proof.validate_methods(idx,src,methods,views)
            self.assertEqual(int((methods[idx>=0]==1).sum()),1)
        with self.assertRaisesRegex(ValueError, 'padding'):
            proof.validate_methods(idx,src,np.array([[2,1],[2,0]]),views)
        with self.assertRaisesRegex(ValueError, 'origin code'):
            proof.validate_methods(idx,src,np.array([[0,1],[1,0]]),views)

    def test_unwrapping(self):
        uv = np.asarray([[[2.,2.],[5.,2.],[5.,6.]],[[5.,6.],[2.,6.],[2.,2.]],[[np.nan, np.nan]]*3])
        a = proof.atlas_faces(uv,9,9)
        self.assertEqual(int((a>=0).sum()),12)
        self.assertTrue((a[2:6,2:5]>=0).all())
        self.assertTrue((a[6:,:]==-1).all())

    def test_axes(self):
        self.assertEqual([proof.relative_direction(n)['direction'] for n in ([1,0,0],[0,1,0],[-1,0,0],[0,-1,0])],['东','北','西','南'])
