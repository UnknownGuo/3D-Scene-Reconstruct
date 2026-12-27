import unittest, json, os
from pathlib import Path
import numpy as np
from observations import geometry, sites

class Inputs(unittest.TestCase):
    def test_modeling_only(self):
        import intake
        for site in sites:
            c=geometry(site)[0]
            r=intake.frame(site,c)
            self.assertEqual((r['name'],r['role'],r['shape']),(c['name'],'modeling',list(c['shape'])))
            self.assertEqual(Path(r['photo']).name,c['name'])
            self.assertTrue(r['key'].isascii())
            self.assertEqual(len(r['sha256']),64)
            with self.assertRaises(ValueError):intake.frame(site,dict(c,role='reserved',path='missing'))

    def test_stage_split_full_resolution(self):
        import intake, tempfile, tarfile, io, hashlib
        from PIL import Image
        with tempfile.TemporaryDirectory(dir='.') as loc:
            frames=[intake.frame(s,geometry(s)[0]) for s in sites]
            p=intake.stage(Path(loc),frames,'smoke')
            with tarfile.open(p) as tar:
                rows=json.load(tar.extractfile('smoke.json'))
                self.assertEqual(len(rows),len(sites))
                for row,src in zip(rows,frames):
                    self.assertNotIn('photo',row)
                    buf=tar.extractfile(row['key']).read()
                    self.assertEqual(row['input_sha'],hashlib.sha256(buf).hexdigest())
                    self.assertEqual(Image.open(io.BytesIO(buf)).size[::-1],tuple(src['shape']))
                    self.assertEqual(row['name'],src['name'])
            with self.assertRaises(ValueError):intake.stage(Path(loc),[frames[0],frames[0]],'bad')

    def test_disjoint_batches(self):
        import intake
        self.assertTrue(hasattr(intake,'pack'),'missing producer')
        import tempfile,tarfile,hashlib
        with tempfile.TemporaryDirectory(dir='.') as loc:
            cameras={s:geometry(s)[:2] for s in sites}
            batches=intake.pack(cameras,Path(loc),2)
            covered=[]
            for row in batches:
                p=Path(loc)/row['archive']
                self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),row['sha256'])
                with tarfile.open(p) as tar:
                    rows=json.load(tar.extractfile(p.stem+'.json'))
                    self.assertEqual(set(r['site'] for r in rows),set(sites))
                    covered.extend((r['site'],r['name']) for r in rows)
            self.assertEqual(sorted(covered),sorted((s,r['name']) for s in sites for r in cameras[s]))

    def test_supplement_balances_small_blocks(self):
        import intake
        self.assertTrue(hasattr(intake,'supplement'),'no deterministic supplemental coverage')
        for count in (69,112,1080):
            taken=set(i for i in range(count) if i%12<4)
            add=intake.supplement(count)
            self.assertFalse(set(add)&taken);self.assertEqual(len(add),len(set(add)))
            self.assertGreaterEqual(len(add)+len(taken),min(72,count))
            self.assertEqual(add,intake.supplement(count))
            self.assertGreater(len(add),0)

    def test_independent_supplement_archive(self):
        import intake,tempfile,tarfile
        self.assertTrue(hasattr(intake,'enrich'),'missing supplement archive')
        key=next(iter(sites));frames=geometry(key)[:8]
        with tempfile.TemporaryDirectory(dir='.') as loc:
            row=intake.enrich({key:frames},Path(loc))
            self.assertEqual(row['archive'],'part12.tar')
            self.assertEqual(row['frames'],4)
            with tarfile.open(Path(loc)/row['archive']) as data:
                self.assertEqual([r['sequence'] for r in json.load(data.extractfile('part12.json'))],[4,5,6,7])
