import unittest
from grid_check import *
class ImageGrid(unittest.TestCase):
    def test_equal_centres(self):
        a=grid(1200,960)
        self.assertEqual(a.shape,(24,2))
        self.assertEqual(a[:6,0].tolist(),[100,300,500,700,900,1100])
        self.assertEqual(a[::6,1].tolist(),[120,360,600,840])
    def test_spread(self):
        f=[dict(name=str(i).zfill(2),status='located')for i in range(24)]
        self.assertEqual([t['name']for t in frames(f[::-1],4)],['03','09','15','21'])
        for r in f[:10]:r['status']='no pose'
        self.assertEqual(len(frames(f,100)),14)
        self.assertEqual(frames([],1),[])
    def test_unknowns(self):
        a=scores('BGTVWXX','GGNBWGB')
        self.assertEqual(a['valid'],5);self.assertEqual(a['hits'],2)
        self.assertEqual(a['fraction'],.4);self.assertEqual(a['missing'],1)
        self.assertEqual(a['classes']['B'],dict(predicted=1,observed=1,matched=0))
        self.assertIsNone(scores('XX','NN')['fraction'])
    def test_wrong_grid_rejected(self):
        for trial in [['BBB'],['XXXXXX']*5,['XXXXXX']*3+['NNNNNN'],['BBBBBB']*3+['!GGGGG']]:
            with self.assertRaises(ValueError):read_rows(trial)
    def test_change_accounting(self):
        O=lambda x:dict(values=x,edge=dict(count=78,edge3=1.))
        rows=[dict(labels='BBXGG',before=O('BBBGB'),after=O('BVNGG'))]
        m=summarize(rows)
        self.assertEqual(m['worse'],1);self.assertEqual(m['better'],1)
        self.assertEqual(m['before']['valid'],4);self.assertEqual(m['after']['valid'],4)
    def test_projection(self):
        cam=(np.eye(3),np.zeros(3),np.zeros(3),np.array([[150.,0.,150.],[0.,150.,100.],[0.,0.,1.]]),300,200)
        img=np.zeros((200,300,3),'u1');valid=np.ones((200,300),bool)
        geom=(np.array([[[-2.,-2.,5.],[2.,-2.,5.],[0.,2.,5.]],[[-2.,-2.,6.],[2.,-2.,6.],[0.,2.,6.]]]),np.array([ord('B'),ord('G')]),np.zeros(2))
        m=project_scene(geom,cam,img,valid,np.array([[150,100],[4,4]]))
        self.assertEqual(m['values'],'BN')
if __name__=='__main__':unittest.main()
