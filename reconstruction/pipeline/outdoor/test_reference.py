import unittest
from reference_audit import *
def sample():
    v=[]
    for j in range(24):
        x=float(j%6);y=float((j//6)*3)
        h=45.+(j%3)
        v.append(dict(role='model',name=str(j),rel_alt=h,abs_alt=h+100+(20 if j>=12 else 0),
                      x=x,y=y,z=h,dt='2025:01:20 08:%02d:%02d'%(0 if j<12 else 3,j)))
    return v
class TestReference(unittest.TestCase):
    def test_unknown_times(self):
        self.assertIsNone(sec('ND'))
        seq=sample()
        for t in seq:t['dt']=None
        self.assertEqual(len(segments(seq)),1)
        self.assertTrue(metadata(seq)['warning'])
    def test_shift(self):
        seq=sample();a=metadata(seq)
        self.assertTrue(a['warning'])
        self.assertAlmostEqual(a['span'],20.)
        self.assertEqual(len(a['blocks']),2)
        for t in seq[12:]:t['role']='check'
        m=metadata(seq)
        self.assertFalse(m['warning'])
        self.assertIsNone(m['span'])
        self.assertEqual(m['blocks'][0]['n'],12)
    def test_missing(self):
        seq=sample()
        for t in seq:t['rel_alt']=None
        self.assertIsNone(metadata(seq)['overall'])
        self.assertFalse(metadata(seq)['warning'])
    def test_synthetic_fit(self):
        seq=sample()
        data=dict(projection=dict(alt='rel_alt'),delta=[dict(frame=t['name'],err_m=[0.,0.,0.],excluded_from_fit=i%4==0) for i,t in enumerate(seq)])
        d=options(seq,data)
        self.assertEqual((d['train'],d['test']),(18,6))
        self.assertLess(d['rel_alt']['held']['xyz']['max'],1.e-6)
        self.assertGreater(d['abs_alt']['held']['xyz']['p50'],1.)
    def test_ledger(self):
        seq=sample();src=dict(files=seq,digest=fingerprint(seq),origin={})
        self.assertTrue(review(src)['warning'])
        seq[0]['name']='other'
        with self.assertRaises(ValueError):review(src)

class ReferenceClockTests(unittest.TestCase):
    def test_iso_offsets_precision_and_gap(self):
        for stamp, count in [
            ('2026-01-02T05:00:59.999999+01:00', 1), ('2026-01-02T05:01:00+01:00', 1),
            ('2026-01-02T05:01:00.000001+01:00', 2), ('2026-01-02T04:03:00Z', 2),
            ('2026-01-02T03:59:59.999999Z', 2), ('2026:01:02 04:00:01', 2),
        ]:
            with self.subTest(stamp=stamp):
                self.assertEqual(len(segments([dict(dt='2026-01-02T04:00:00Z'), dict(dt=stamp)])), count)
        self.assertIsNone(sec('2026:01:02 04:00:01+01:60'))


class AlignedReferenceTests(unittest.TestCase):
    def test_preflight_reopens_signed_vertical_errors_by_segment(self):
        import tempfile
        from unittest.mock import patch
        from integrated import preflight
        seq=sample()
        origin=dict(alt='rel_alt')
        src=dict(origin=origin, files=seq, digest=fingerprint(seq))
        # Two synthetic flight segments. Opposite offsets distinguish the sign
        # of the recorded vertical residual from its Euclidean magnitude.
        align=dict(source=src["digest"], projection=origin, delta=[
            dict(frame=t["name"], excluded_from_fit=i%4==0,
                 err_m=[0.,0.,-2. if i < 12 else 3.])
            for i,t in enumerate(seq)])
        with tempfile.TemporaryDirectory() as tmp, patch("reference_audit.path_for", return_value=Path(tmp)):
            p=Path(tmp)
            save(p/"source.json",src)
            result=preflight("sample","trial",p)
            self.assertNotIn("alternative",result)
            save(p/"alignment.json",align)
            result=preflight("sample","trial",p)
            self.assertEqual(result,load(p/"diagnostics/reference.json"))
            self.assertEqual(result,preflight("sample","trial",p))
            self.assertEqual(result["alignment"],fingerprint(align))
            self.assertEqual(len(result["blocks"]),2)
            for block,offset in zip(result["blocks"],(-2.,3.)):
                self.assertEqual((block["registered_tags"],block["check"]),(12,3))
                self.assertEqual(block["errors"]["xyz"]["n"],3)
                self.assertEqual(block["errors"]["z"]["p50"],abs(offset))
                self.assertEqual(block["vertical_signed"]["p50"],offset)
            align["delta"][0]["err_m"][2]=0.
            save(p/"alignment.json",align)
            with self.assertRaisesRegex(ValueError,"different diagnostic"):
                preflight("sample","trial",p)

    def test_invalid_clock_suffixes_do_not_invent_a_time(self):
        for field, value in [("original_subseconds",1), ("original_subseconds","0O1"),
                             ("original_offset",True), ("original_offset","+2359")]:
            with self.subTest(field=field,value=value):
                result=dji_meta.capture_time("2026:01:02 03:04:05",None,None,**{field:value})
                self.assertFalse(result["dt_sort"])


if __name__ == "__main__":
    unittest.main()
