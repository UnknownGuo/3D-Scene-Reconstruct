import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import prefetch_masks as pre
from coreio import sha, save, load, fingerprint


class FrameScope(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = self.root = Path(self.temp.name)/'survey'
        self.work = root.parent/'stage'
        self.work.mkdir()
        (root/'mvs/images').mkdir(parents=True)
        (root/'mvs/images/A.JPG').write_bytes(b'photo')
        files=[dict(name='A.JPG',role='model'),dict(name='B.JPG',role='check')]
        save(root/'source.json',dict(files=files,digest=fingerprint(files)))
        save(root/'dense_plan.json',dict(images=['A.JPG'],source=fingerprint(files)))
        save(root/'undistorted.json',dict(images={'A.JPG':'hash'}))

    def staged(self):
        pre.prepare(self.root,self.work)
        meta=dict(names={'A.JPG':'hash'})
        save(self.work/'masks/binding.json',meta)
        path=self.work/'masks/A.npz'
        path.write_bytes(b'mock')
        save(self.work/'semantic.json',dict(frames=[dict(name='A.JPG',sha256=sha(path))],
             counts={'1':1},source=fingerprint(meta),peak_MiB=42))
        return path

    def test_only_registered_model_images(self):
        p=self.root/'dense_plan.json'
        save(p,dict(load(p),images=['A.JPG','B.JPG']))
        save(self.root/'undistorted.json',dict(images={'A.JPG':'hash','B.JPG':'hash2'}))
        with self.assertRaisesRegex(ValueError,'wrong split'):
            pre.prepare(self.root,self.work)
        self.assertFalse((self.work/'mvs').exists())

    def test_protect_primary(self):
        self.staged()
        (self.root/'masks').mkdir()
        with self.assertRaisesRegex(ValueError,'existing results'):
            pre.publish(self.root,self.work)
        self.assertTrue((self.work/'masks/A.npz').is_file())
        self.assertFalse(list((self.root/'masks').iterdir()))

    def test_fail_closed(self):
        self.staged().write_bytes(b'torn')
        with self.assertRaisesRegex(ValueError,'bad frame'):
            pre.publish(self.root,self.work)
        self.assertFalse((self.root/'masks').exists())

    def test_photo_id_change(self):
        self.staged()
        save(self.root/'undistorted.json',dict(images={'A.JPG':'newhash'}))
        with self.assertRaisesRegex(ValueError,'drift'):
            pre.publish(self.root,self.work)

    def test_resume_and_verify(self):
        self.staged()
        pre.prepare(self.root,self.work)
        pre.publish(self.root,self.work)
        self.assertEqual((self.root/'masks/A.npz').read_bytes(),b'mock')
        self.assertFalse((self.root/'semantic.json').exists())
        save(self.root/'semantic.json',dict(load(self.work/'semantic.json'),peak_MiB=0.))
        pre.verify(self.root,self.work)
        save(self.root/'semantic.json',dict(load(self.work/'semantic.json'),counts={'1':2}))
        with self.assertRaisesRegex(ValueError,'changed counts'):
            pre.verify(self.root,self.work)

    def test_frozen_and_interrupted(self):
        for f in ('freeze.json','evaluation','semantic.json','masks'):
            p=self.root/f
            p.touch()
            self.assertFalse(pre.available(self.root))
            p.unlink()
        self.assertTrue(pre.available(self.root))

    def test_gap(self):
        self.staged()
        save(self.work/'semantic.json',dict(load(self.work/'semantic.json'),frames=[]))
        with self.assertRaisesRegex(ValueError,'incomplete segmentation'):
            pre.publish(self.root,self.work)
        self.assertFalse((self.root/'masks').exists())
