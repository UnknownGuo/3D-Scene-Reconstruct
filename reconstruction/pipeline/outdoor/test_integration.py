"""No image decoding. Validate public-stage contracts and non-overwriting of legacy entries."""
import unittest
from integrated import *
from gap_survey import group_jobs
from diagnose_gaps import footprint
class OutdoorTests(unittest.TestCase):
    def test_empty_inputs(self):
        a=parser().parse_args(['--id','flight_01','--images',str(X/'no-photo-dir-test')])
        with self.assertRaises(ValueError):prepare(a)
    def test_avoid_input_and_output_alias(self):
        a=parser().parse_args(['--id','x-1','--images',str(X),'--batch','prod','--pilot-batch','prod'])
        with self.assertRaises(ValueError):prepare(a)
    def test_default_subject(self):
        a=parser().parse_args(['--id','new-2','--images',str(X)])
        root,trial,pilot,_=prepare(a)
        self.assertIsNone(a.building)
        self.assertEqual(a.through,'refined')
        self.assertEqual(root.parent,pilot.parent)
        self.assertNotEqual(root,pilot)
    def test_invalid_keys(self):
        a=parser().parse_args(['--id','test','--images',str(X),'--building','.../x'])
        with self.assertRaises(ValueError):prepare(a)
        for key in ['__','../','block/building','a'*64]:
            with self.assertRaises(ValueError):path_for(key)
    def test_dependency(self):
        record=revision()
        for name in ['outdoor/agent_loop.py','outdoor/architect.py','outdoor/integrated.py','outdoor/competition.py','outdoor/bake.py','outdoor/reference_audit.py','src/v5/display.sh','outdoor/lock_scene.py']:
            self.assertIn(name,record)
    def test_footprint(self):
        self.assertIsNone(footprint({}))
        self.assertIsNone(footprint(dict(x=0,y=0,rel_alt=60,gimbal_pitch=20,gimbal_yaw=90)))
        self.assertTrue(np.allclose(footprint(dict(x=45,y=20,rel_alt=60,gimbal_pitch=-45,gimbal_yaw=90)),[105,20]))
    def test_no_query_in_recovery(self):
        rows=[dict(name=str(i),camera=0,x=i,y=i,role='model' if i!=1 else 'check')for i in range(15)]
        source=dict(files=rows,digest=fingerprint(rows))
        result=group_jobs(source,dict(missing=['0'],source=source['digest']))
        self.assertEqual(len(result),1)
        self.assertNotIn('1',result[0]['references'])
        with self.assertRaises(ValueError):group_jobs(source,dict(missing=['1'],source=source['digest']))
if __name__=='__main__':unittest.main()
